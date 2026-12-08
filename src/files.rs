//! Read-only local file tools and a separate content-addressed evidence store.

use crate::*;
use cap_std::{
    ambient_authority,
    fs::{Dir, OpenOptions},
};
use serde_json::json;
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const MAX_SCAN: usize = 64 * 1024 * 1024;
const MAX_VIEW: usize = 16 * 1024;
const MAX_LINES: u64 = 120;
const MAX_MATCHES: usize = 20;
const MAX_DIR_ENTRIES: usize = 256;

pub struct LocalFiles {
    roots: Arc<[Dir]>,
}

impl LocalFiles {
    /// Each operator-chosen root is opened once; model paths are relative to
    /// these capabilities. Changing the ambient cwd does not change a grant.
    pub fn new(roots: &[PathBuf]) -> io::Result<Self> {
        if roots.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "at least one root is required",
            ));
        }
        let roots = roots
            .iter()
            .map(|p| Dir::open_ambient_dir(p, ambient_authority()))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            roots: roots.into(),
        })
    }
}

impl ToolExecutor for LocalFiles {
    fn definitions(&self) -> Vec<ToolDefinition> {
        let definition = |name: &str, description: &str, extra: Value, required: &[&str]| {
            let mut parameters = json!({"type":"object", "required":required, "additionalProperties":false,
            "properties": {
                "root":{"type":"integer", "minimum":0, "maximum":self.roots.len() - 1, "description":"Zero-based root index. Default 0."},
                "path":{"type":"string", "description":"Path relative to that root. Use . for the root directory."}
            }});
            parameters["properties"]
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            ToolDefinition {
                name: name.into(),
                description: description.into(),
                parameters,
            }
        };
        vec![
            definition("read_file", "Read a text file by one-based inclusive line range (invalid UTF-8 is shown lossily) (at most 120 lines). Defaults to the first 40 lines.", json!({
                "start_line":{"type":"integer","minimum":1}, "end_line":{"type":"integer","minimum":1}
            }), &["path"]),
            definition("grep", "Find a literal substring in one text file (invalid UTF-8 is shown lossily). Returns matching lines in file order (at most 20).", json!({
                "pattern":{"type":"string", "minLength":1, "maxLength":256}
            }), &["path", "pattern"]),
            definition("list_dir", "List names in one directory, without reading its children.", json!({}), &["path"]),
        ]
    }

    async fn execute(
        &self,
        tool: &str,
        args: Arguments,
        _info: CallInfo<'_>,
        context: CallContext,
    ) -> Result<ToolOutput, ToolError> {
        let roots = self.roots.clone();
        let operation = match tool {
            "read_file" => Operation::Read(parse(args)?),
            "grep" => Operation::Grep(parse(args)?),
            "list_dir" => Operation::List(parse(args)?),
            _ => {
                return Err(ToolError::Refused(
                    "This adapter only offers read_file, grep, and list_dir.".into(),
                ))
            }
        };
        tokio::task::spawn_blocking(move || {
            if context.remaining().is_zero() {
                return Err(ToolError::Refused("The task deadline has expired.".into()));
            }
            match operation {
                Operation::Read(args) => read(&roots, args),
                Operation::Grep(args) => grep(&roots, args),
                Operation::List(args) => list(&roots, args),
            }
        })
        .await
        .map_err(|_| ToolError::Failed("The file operation could not finish.".into()))?
    }
}

enum Operation {
    Read(ReadArgs),
    Grep(GrepArgs),
    List(ListArgs),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadArgs {
    #[serde(default)]
    root: usize,
    path: String,
    start_line: Option<u64>,
    end_line: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GrepArgs {
    #[serde(default)]
    root: usize,
    path: String,
    pattern: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListArgs {
    #[serde(default)]
    root: usize,
    path: String,
}

fn parse<T: serde::de::DeserializeOwned>(args: Arguments) -> Result<T, ToolError> {
    serde_json::from_value(Value::Object(args))
        .map_err(|_| invalid("Arguments do not match the offered tool schema."))
}

fn invalid(detail: &str) -> ToolError {
    ToolError::InvalidArguments(detail.into())
}
fn failed(detail: &str) -> ToolError {
    ToolError::Failed(detail.into())
}

fn local_root<'a>(roots: &'a [Dir], root: usize, path: &str) -> Result<&'a Dir, ToolError> {
    let dir = roots
        .get(root)
        .ok_or_else(|| ToolError::Refused("Root index is not granted.".into()))?;
    if path.is_empty()
        || path.contains('\0')
        || Path::new(path)
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(ToolError::Refused(
            "Use a path relative to a granted root, without '..'.".into(),
        ));
    }
    Ok(dir)
}

fn file_error(operation: &str, error: io::Error) -> ToolError {
    let detail = format!("{operation}: {error}");
    if error.kind() == io::ErrorKind::PermissionDenied {
        ToolError::Refused(detail)
    } else {
        ToolError::Failed(detail)
    }
}

fn open_regular(dir: &Dir, path: &str) -> Result<impl Read, ToolError> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = dir
        .open_with(path, &options)
        .map_err(|e| file_error("Could not open input", e))?;
    let metadata = file
        .metadata()
        .map_err(|e| file_error("Could not stat input", e))?;
    if !metadata.is_file() {
        return Err(ToolError::Refused("Only regular files may be read.".into()));
    }
    Ok(file.take((MAX_SCAN + 1) as u64))
}

fn observed(source: String, start: usize, range: Option<LineRange>, bytes: Vec<u8>) -> Observation {
    let end_exclusive = (start + bytes.len()) as u64;
    Observation {
        span: SourceSpan {
            source,
            bytes: Some(ByteRange {
                start: start as u64,
                end_exclusive,
            }),
            lines: range,
        },
        bytes,
    }
}

fn read(roots: &[Dir], args: ReadArgs) -> Result<ToolOutput, ToolError> {
    let dir = local_root(roots, args.root, &args.path)?;
    let start = args.start_line.unwrap_or(1);
    let end = args.end_line.unwrap_or(start.saturating_add(39));
    if start == 0 || end < start || end - start >= MAX_LINES {
        return Err(invalid(
            "Use a one-based inclusive range of at most 120 lines.",
        ));
    }
    let mut reader = BufReader::new(open_regular(dir, &args.path)?);
    let mut line = Vec::new();
    let mut offset = 0usize;
    let mut selected_offset = 0usize;
    let mut selected = Vec::new();
    let mut first = None;
    let mut last = 0;
    let mut number = 0u64;
    while number < end {
        line.clear();
        let count = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| file_error("Could not read input", e))?;
        if count == 0 {
            break;
        }
        if offset + count > MAX_SCAN {
            return Err(failed(
                "Line scan exceeded the 64 MiB bound before the requested range ended.",
            ));
        }
        number += 1;
        if number >= start {
            if first.is_none() {
                first = Some(number);
                selected_offset = offset;
            }
            if selected.len() + count > MAX_VIEW {
                return Err(invalid("The range exceeds 16 KiB; request fewer lines."));
            }
            selected.extend_from_slice(&line);
            last = number;
        }
        offset += count;
    }
    let range = match first {
        Some(first) => Some(LineRange { first, last }),
        None if start == 1 && number == 0 => None,
        None => return Err(invalid("The range starts after the last line.")),
    };
    let text = String::from_utf8_lossy(&selected);
    if text.len() > MAX_VIEW {
        return Err(invalid(
            "The decoded range exceeds 16 KiB; request fewer lines.",
        ));
    }
    let lossy = matches!(text, std::borrow::Cow::Owned(_));
    let source = format!("{}:{}", args.root, args.path);
    let view = json!({"source":source,"lines":range,"text":text,"lossy":lossy});
    Ok(ToolOutput {
        view,
        observations: vec![observed(source, selected_offset, range, selected)],
    })
}

fn grep(roots: &[Dir], args: GrepArgs) -> Result<ToolOutput, ToolError> {
    let dir = local_root(roots, args.root, &args.path)?;
    if args.pattern.is_empty() || args.pattern.len() > 256 || args.pattern.contains('\n') {
        return Err(invalid(
            "Use a nonempty literal substring of at most 256 bytes on one line.",
        ));
    }
    let mut reader = BufReader::new(open_regular(dir, &args.path)?);
    let source = format!("{}:{}", args.root, args.path);
    let mut matches = Vec::new();
    let mut observations = Vec::new();
    let mut line = Vec::new();
    let mut searched = Vec::new();
    let mut offset = 0usize;
    let mut number = 0u64;
    let mut shown = 0usize;
    let mut truncated = false;
    let mut scan_truncated = false;
    let mut lossy = false;
    loop {
        line.clear();
        let count = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| file_error("Could not read input", e))?;
        if count == 0 {
            break;
        }
        number += 1;
        if offset + count > MAX_SCAN {
            line.truncate(MAX_SCAN - offset);
            scan_truncated = true;
            truncated = true;
            if line.is_empty() {
                number -= 1;
                break;
            }
        }
        if matches.is_empty() {
            searched.extend_from_slice(&line);
        }
        let text = String::from_utf8_lossy(&line);
        lossy |= matches!(text, std::borrow::Cow::Owned(_));
        if text.contains(&args.pattern) {
            if matches.len() == MAX_MATCHES || shown + text.len() > MAX_VIEW {
                if matches.is_empty() {
                    return Err(failed("A matching line exceeds the 16 KiB view limit."));
                }
                truncated = true;
                break;
            }
            searched.clear();
            shown += text.len();
            matches.push(json!({"line":number,"text":text}));
            observations.push(observed(
                source.clone(),
                offset,
                Some(LineRange {
                    first: number,
                    last: number,
                }),
                line.clone(),
            ));
        }
        offset += line.len();
        if scan_truncated {
            break;
        }
    }
    if matches.is_empty() {
        let lines = if number == 0 {
            None
        } else {
            Some(LineRange {
                first: 1,
                last: number,
            })
        };
        observations.push(observed(source.clone(), 0, lines, searched));
    }
    Ok(ToolOutput {
        view: json!({"source":source,"matches":matches,"truncated":truncated,"scan_truncated":scan_truncated,"scanned_bytes":offset,"lossy":lossy}),
        observations,
    })
}

fn list(roots: &[Dir], args: ListArgs) -> Result<ToolOutput, ToolError> {
    let dir = local_root(roots, args.root, &args.path)?;
    let entries = dir
        .read_dir(&args.path)
        .map_err(|e| file_error("Could not list directory", e))?;
    let mut names = std::collections::BinaryHeap::new();
    let mut non_utf8_names = 0usize;
    let mut total = 0usize;
    for entry in entries {
        total += 1;
        let name = entry
            .map_err(|e| file_error("Could not list directory", e))?
            .file_name();
        match name.into_string() {
            Ok(name) => {
                names.push(name);
                if names.len() > MAX_DIR_ENTRIES {
                    names.pop();
                }
            }
            Err(_) => non_utf8_names += 1,
        }
    }
    let mut names = names.into_sorted_vec();
    let source = format!("{}:{}", args.root, args.path);
    let view = loop {
        let truncated = total > names.len() + non_utf8_names;
        let view = json!({"source":source,"names":names,"non_utf8_names":non_utf8_names,"total":total,"truncated":truncated});
        let bytes = serde_json::to_vec(&view)
            .map_err(|_| failed("Could not encode the directory observation."))?;
        if bytes.len() <= MAX_VIEW {
            break (view, bytes);
        }
        if names.pop().is_none() {
            return Err(failed("Directory metadata exceeds the 16 KiB view limit."));
        }
    };
    Ok(ToolOutput {
        view: view.0,
        observations: vec![Observation {
            span: SourceSpan {
                source,
                bytes: None,
                lines: None,
            },
            bytes: view.1,
        }],
    })
}

/// Stores `DIR/<sha256>` with no replacement of existing bytes. `DIR` must be
/// an operator-owned write destination, separate from any untrusted workspace.
pub struct DirectorySink {
    root: PathBuf,
}

impl DirectorySink {
    pub fn new(root: PathBuf) -> io::Result<Self> {
        std::fs::create_dir_all(&root)?;
        Ok(Self {
            root: root.canonicalize()?,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl EvidenceSink for DirectorySink {
    async fn save(
        &self,
        evidence: EvidenceWrite<'_>,
        context: CallContext,
    ) -> Result<String, String> {
        // Digest is core-issued. Validate it here too for callers of this adapter.
        let digest = evidence.sha256;
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || sha256(&evidence.observation.bytes) != digest
        {
            return Err("Evidence digest does not match its bytes.".into());
        }
        let root = self.root.clone();
        let digest = digest.to_owned();
        let bytes = evidence.observation.bytes.clone();
        tokio::task::spawn_blocking(move || {
            if context.remaining().is_zero() {
                return Err("The task deadline has expired.".into());
            }
            let path = root.join(&digest);
            let mut tmp = tempfile::NamedTempFile::new_in(&root)
                .map_err(|_| "Could not stage evidence bytes.")?;
            tmp.write_all(&bytes)
                .map_err(|_| "Could not write evidence bytes.")?;
            match tmp.persist_noclobber(&path) {
                Ok(_) => (),
                Err(e) if e.error.kind() == io::ErrorKind::AlreadyExists => {
                    let mut existing = Vec::new();
                    std::fs::File::open(path)
                        .and_then(|file| {
                            file.take(bytes.len() as u64 + 1).read_to_end(&mut existing)
                        })
                        .map_err(|_| "Could not read back existing evidence bytes.")?;
                    if existing != bytes {
                        return Err("Existing evidence bytes do not match their digest.".into());
                    }
                }
                Err(_) => return Err("Could not publish evidence bytes.".into()),
            }
            Ok(format!("sha256:{digest}"))
        })
        .await
        .map_err(|_| "The evidence write could not finish.")?
    }
}
