//! The flags of one command: a name to a value, and the names that take no value.

use std::collections::BTreeMap;

/// The flags of one command: a name to a value, and the names that take no value.
pub struct Flags {
    values: BTreeMap<String, String>,
    switches: Vec<String>,
}

impl Flags {
    pub fn parse(args: &[String]) -> Result<Flags, String> {
        let mut values = BTreeMap::new();
        let mut switches = Vec::new();
        let mut at = 0;
        while at < args.len() {
            let name = args[at].trim_start_matches('-').to_string();
            if !args[at].starts_with("--") || name.is_empty() {
                return Err(format!("{} is not a flag; flags are written --name value", args[at]));
            }
            if let Some((name, value)) = name.split_once('=') {
                values.insert(name.to_string(), value.to_string());
                at += 1;
                continue;
            }
            let next = args.get(at + 1);
            match next {
                Some(value) if !value.starts_with("--") => {
                    values.insert(name, value.clone());
                    at += 2;
                }
                _ => {
                    switches.push(name);
                    at += 1;
                }
            }
        }
        Ok(Flags { values, switches })
    }

    pub fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(|value| value.as_str())
    }

    pub fn need(&self, name: &str) -> Result<&str, String> {
        self.value(name).ok_or_else(|| format!("--{name} is required"))
    }

    pub fn number(&self, name: &str, fallback: usize) -> Result<usize, String> {
        match self.value(name) {
            None => Ok(fallback),
            Some(text) => text.parse::<usize>().map_err(|_| format!("--{name} {text} is not a number")),
        }
    }

    pub fn switch(&self, name: &str) -> bool {
        self.switches.iter().any(|switch| switch == name)
    }
}
