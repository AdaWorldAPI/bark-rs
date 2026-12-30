//! Reads the tensors of a PyTorch checkpoint: a zip archive of raw storages and one
//! pickle that describes them.
//!
//! A pickle is a program that may call any Python function. This reader calls none.
//! It knows how a tensor is described and turns every other object into a blank.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::rc::Rc;

use crate::Error;

/// Row-major values.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The tensors of one model by name.
#[derive(Debug, Default)]
pub(crate) struct Tensors(pub HashMap<String, Tensor>);

impl Tensors {
    pub fn take(&mut self, name: &str) -> Result<Tensor, Error> {
        self.0
            .remove(name)
            .ok_or_else(|| Error::Tensor(name.into()))
    }

    /// The values, if the shape is the expected one.
    pub fn exact(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
        let t = self.take(name)?;
        if t.shape == shape {
            Ok(t.data)
        } else {
            Err(Error::Tensor(name.into()))
        }
    }
}

#[derive(Clone, Debug)]
struct Stored {
    key: String,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

#[derive(Clone, Debug)]
enum Value {
    Blank,
    Int(i64),
    Text(String),
    Global(String),
    Tuple(Vec<Value>),
    Dict(Rc<RefCell<Vec<(Value, Value)>>>),
    /// Key of a storage of 32-bit floats.
    Storage(String),
    Tensor(Stored),
}

type Parsed<T> = Result<T, String>;

struct Pickle<'a> {
    bytes: &'a [u8],
    stack: Vec<Value>,
    marks: Vec<usize>,
    memo: HashMap<usize, Value>,
}

impl<'a> Pickle<'a> {
    fn load(bytes: &'a [u8]) -> Parsed<Value> {
        let mut p = Pickle {
            bytes,
            stack: vec![],
            marks: vec![],
            memo: HashMap::new(),
        };
        while !p.step()? {}
        p.pop()
    }

    fn take(&mut self, n: usize) -> Parsed<&'a [u8]> {
        let bytes = self.bytes;
        let head = bytes.get(..n).ok_or("pickle ends too early")?;
        self.bytes = &bytes[n..];
        Ok(head)
    }

    /// An unsigned number of `n` bytes, lowest first.
    fn number(&mut self, n: usize) -> Parsed<usize> {
        Ok(self
            .take(n)?
            .iter()
            .rev()
            .fold(0, |v, &b| v << 8 | usize::from(b)))
    }

    fn line(&mut self) -> Parsed<String> {
        let end = self
            .bytes
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("pickle ends too early")?;
        let line = String::from_utf8_lossy(self.take(end)?).into_owned();
        self.take(1)?;
        Ok(line)
    }

    fn pop(&mut self) -> Parsed<Value> {
        self.stack
            .pop()
            .ok_or_else(|| "pickle stack is empty".into())
    }

    fn since_mark(&mut self) -> Parsed<Vec<Value>> {
        let at = self
            .marks
            .pop()
            .filter(|&at| at <= self.stack.len())
            .ok_or("pickle has no mark")?;
        Ok(self.stack.split_off(at))
    }

    fn push_tuple(&mut self, n: usize) -> Parsed<()> {
        let at = self
            .stack
            .len()
            .checked_sub(n)
            .ok_or("pickle stack is empty")?;
        let items = self.stack.split_off(at);
        self.stack.push(Value::Tuple(items));
        Ok(())
    }

    fn set(&mut self, items: Vec<Value>) -> Parsed<()> {
        if let Some(Value::Dict(d)) = self.stack.last() {
            let mut items = items.into_iter();
            while let (Some(k), Some(v)) = (items.next(), items.next()) {
                d.borrow_mut().push((k, v));
            }
        }
        Ok(())
    }

    /// Runs one instruction; true at the end.
    fn step(&mut self) -> Parsed<bool> {
        let op = self.take(1)?[0];
        match op {
            0x80 => drop(self.take(1)?),
            b'.' => return Ok(true),
            b'(' => self.marks.push(self.stack.len()),
            b'}' => self.stack.push(Value::Dict(Rc::default())),
            b')' => self.stack.push(Value::Tuple(vec![])),
            b']' | b'N' | 0x88 | 0x89 => self.stack.push(Value::Blank),
            b'G' => {
                self.take(8)?;
                self.stack.push(Value::Blank);
            }
            b'K' | b'M' | b'J' => {
                let v = match op {
                    b'K' => self.number(1)? as i64,
                    b'M' => self.number(2)? as i64,
                    _ => i64::from(self.number(4)? as u32 as i32),
                };
                self.stack.push(Value::Int(v));
            }
            0x8a => {
                let n = self.number(1)?;
                let v = if n < 8 {
                    Value::Int(self.number(n)? as i64)
                } else {
                    self.take(n).map(|_| Value::Blank)?
                };
                self.stack.push(v);
            }
            b'X' | b'T' | b'U' | b'B' | b'C' => {
                let n = self.number(if matches!(op, b'U' | b'C') { 1 } else { 4 })?;
                let text = String::from_utf8_lossy(self.take(n)?).into_owned();
                self.stack.push(Value::Text(text));
            }
            b'c' => {
                let (module, name) = (self.line()?, self.line()?);
                self.stack.push(Value::Global(format!("{module}.{name}")));
            }
            b'q' | b'r' => {
                let key = self.number(if op == b'q' { 1 } else { 4 })?;
                let top = self.stack.last().ok_or("pickle stack is empty")?.clone();
                self.memo.insert(key, top);
            }
            b'h' | b'j' => {
                let key = self.number(if op == b'h' { 1 } else { 4 })?;
                let v = self
                    .memo
                    .get(&key)
                    .ok_or("pickle refers to nothing")?
                    .clone();
                self.stack.push(v);
            }
            b't' => {
                let items = self.since_mark()?;
                self.stack.push(Value::Tuple(items));
            }
            0x85..=0x87 => self.push_tuple(usize::from(op - 0x84))?,
            b's' => {
                let (v, k) = (self.pop()?, self.pop()?);
                self.set(vec![k, v])?;
            }
            b'u' => {
                let items = self.since_mark()?;
                self.set(items)?;
            }
            b'a' => drop(self.pop()?),
            b'e' => drop(self.since_mark()?),
            b'b' => drop(self.pop()?),
            b'Q' => {
                let id = self.pop()?;
                self.stack.push(storage(id));
            }
            b'R' | 0x81 => {
                let (args, call) = (self.pop()?, self.pop()?);
                self.stack.push(rebuild(call, args));
            }
            _ => return Err(format!("pickle instruction {op:#04x} is not supported")),
        }
        Ok(false)
    }
}

fn storage(id: Value) -> Value {
    match id {
        Value::Tuple(id) => match &id[..] {
            [_, Value::Global(kind), Value::Text(key), ..] if kind == "torch.FloatStorage" => {
                Value::Storage(key.clone())
            }
            _ => Value::Blank,
        },
        _ => Value::Blank,
    }
}

/// The three calls that matter; any other gives a blank.
fn rebuild(call: Value, args: Value) -> Value {
    let (Value::Global(call), Value::Tuple(args)) = (call, args) else {
        return Value::Blank;
    };
    let sizes = |v: &Value| match v {
        Value::Tuple(v) => v
            .iter()
            .map(|v| match v {
                Value::Int(i) => usize::try_from(*i).ok(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>(),
        _ => None,
    };
    match (call.as_str(), &args[..]) {
        ("collections.OrderedDict", _) => Value::Dict(Rc::default()),
        ("torch._utils._rebuild_parameter", [data, ..]) => data.clone(),
        ("torch._utils._rebuild_tensor_v2", [Value::Storage(key), Value::Int(offset), shape, strides, ..]) => {
            match (usize::try_from(*offset), sizes(shape), sizes(strides)) {
                (Ok(offset), Some(shape), Some(strides)) if shape.len() == strides.len() => Value::Tensor(Stored {
                    key: key.clone(),
                    offset,
                    shape,
                    strides,
                }),
                _ => Value::Blank,
            }
        }
        _ => Value::Blank,
    }
}

/// Copies a view out of its storage; `None` if it reaches beyond.
fn gather(all: &[f32], t: &Stored) -> Option<Vec<f32>> {
    let len = t.shape.iter().try_fold(1usize, |n, &s| n.checked_mul(s))?;
    if len == 0 {
        return Some(vec![]);
    }
    let mut last = t.offset;
    for (&s, &step) in t.shape.iter().zip(&t.strides) {
        last = last.checked_add((s - 1).checked_mul(step)?)?;
    }
    if last >= all.len() || len > all.len() {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    let mut at = vec![0; t.shape.len()];
    for _ in 0..len {
        out.push(all[t.offset + at.iter().zip(&t.strides).map(|(a, s)| a * s).sum::<usize>()]);
        for d in (0..at.len()).rev() {
            at[d] += 1;
            if at[d] < t.shape[d] {
                break;
            }
            at[d] = 0;
        }
    }
    Some(out)
}

/// Loads the tensors that `wanted` names, from the file's `model` entry if it has one.
///
/// The name passed to `wanted` is the one without `torch.compile`'s prefix.
pub(crate) fn load(path: &Path, wanted: impl Fn(&str) -> bool) -> Result<Tensors, Error> {
    let file = path.display().to_string();
    let bad = |what: String| Error::Format(file.clone(), what);
    let io = |e| Error::Io(file.clone(), e);
    let mut zip = zip::ZipArchive::new(File::open(path).map_err(io)?).map_err(|e| bad(e.to_string()))?;
    let pickle = zip
        .file_names()
        .find(|n| n.ends_with("/data.pkl"))
        .ok_or_else(|| bad("no data.pkl inside".into()))?
        .to_string();
    let root = pickle.trim_end_matches("data.pkl").to_string();
    let mut bytes = vec![];
    zip.by_name(&pickle)
        .map_err(|e| bad(e.to_string()))?
        .read_to_end(&mut bytes)
        .map_err(io)?;

    let entries = |v: Value| match v {
        Value::Dict(d) => Ok(d.borrow().clone()),
        _ => Err(bad("holds no dictionary".into())),
    };
    let mut top = entries(Pickle::load(&bytes).map_err(bad)?)?;
    if let Some(at) = top
        .iter()
        .position(|(k, _)| matches!(k, Value::Text(k) if k == "model"))
    {
        top = entries(top.swap_remove(at).1)?;
    }

    let mut out = Tensors::default();
    for (k, v) in top {
        let (Value::Text(name), Value::Tensor(t)) = (k, v) else {
            continue;
        };
        let name = name.trim_start_matches("_orig_mod.");
        if !wanted(name) {
            continue;
        }
        let mut raw = vec![];
        zip.by_name(&format!("{root}data/{}", t.key))
            .map_err(|e| bad(e.to_string()))?
            .read_to_end(&mut raw)
            .map_err(io)?;
        let all: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let data = gather(&all, &t).ok_or_else(|| Error::Tensor(name.into()))?;
        out.0.insert(name.into(), Tensor { shape: t.shape, data });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny.pt")
    }

    #[test]
    fn reads_views_of_shared_storages() {
        let mut t = load(&fixture(), |n| n != "skipped").unwrap();
        let mut names: Vec<_> = t.0.keys().cloned().collect();
        names.sort();
        assert_eq!(names, ["column", "parameter", "plain", "turned"]);
        let plain = t.take("plain").unwrap();
        assert_eq!((&plain.shape[..], &plain.data[..]), (&[2, 3][..], &[0., 1., 2., 3., 4., 5.][..]));
        let turned = t.take("turned").unwrap();
        assert_eq!((&turned.shape[..], &turned.data[..]), (&[3, 2][..], &[0., 3., 1., 4., 2., 5.][..]));
        assert_eq!(t.exact("column", &[2]).unwrap(), [1., 4.]);
        assert_eq!(t.exact("parameter", &[1]).unwrap(), [7.5]);
        assert!(t.take("plain").is_err());
    }

    #[test]
    fn broken_pickles_are_errors() {
        let file = File::open(fixture()).unwrap();
        let mut zip = zip::ZipArchive::new(file).unwrap();
        let name = zip
            .file_names()
            .find(|n| n.ends_with("data.pkl"))
            .unwrap()
            .to_string();
        let mut bytes = vec![];
        zip.by_name(&name).unwrap().read_to_end(&mut bytes).unwrap();
        assert!(Pickle::load(&bytes).is_ok());
        for cut in 0..bytes.len() - 1 {
            assert!(Pickle::load(&bytes[..cut]).is_err(), "cut at {cut}");
        }
        // any single changed byte may give nonsense, never a crash
        for at in 0..bytes.len() {
            for flip in [1, 0x40, 0xff] {
                let mut b = bytes.clone();
                b[at] ^= flip;
                let _ = Pickle::load(&b);
            }
        }
        assert!(gather(
            &[0.0; 4],
            &Stored {
                key: String::new(),
                offset: 1,
                shape: vec![2, 2],
                strides: vec![2, 1]
            }
        )
        .is_none());
    }
}
