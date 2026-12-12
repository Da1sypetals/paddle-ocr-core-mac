use std::cell::RefCell;
use std::rc::Rc;

const VOID: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
    "source", "track", "wbr",
];
const BAD_ATTRS: &[&str] = &[
    "class",
    "rel",
    "headers",
    "accept-charset",
    "accesskey",
    "dropzone",
];
const XML_ALLOWED: &[&str] = &[
    "root", "table", "tbody", "thead", "tfoot", "tr", "td", "th", "b", "i", "em", "strong",
    "span", "sup", "sub", "p", "div", "br", "u", "s", "a",
];

#[derive(Debug)]
pub enum Child {
    Text(String),
    Elem(Rc<Soup>),
}

#[derive(Debug)]
pub struct Soup {
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Child>,
    text_cache: RefCell<Option<String>>,
    html_cache: RefCell<Option<String>>,
}

impl Soup {
    pub fn new(name: &str) -> Soup {
        Soup {
            name: name.to_string(),
            attrs: Vec::new(),
            children: Vec::new(),
            text_cache: RefCell::new(None),
            html_cache: RefCell::new(None),
        }
    }

    pub fn with_parts(name: &str, attrs: Vec<(String, String)>, children: Vec<Child>) -> Soup {
        Soup {
            name: name.to_string(),
            attrs,
            children,
            text_cache: RefCell::new(None),
            html_cache: RefCell::new(None),
        }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn get_text(&self, separator: &str, strip: bool) -> String {
        if separator == " " && strip {
            if let Some(t) = self.text_cache.borrow().as_ref() {
                return t.clone();
            }
        }
        let mut parts: Vec<String> = Vec::new();
        collect_strings(self, strip, &mut parts);
        let result = parts.join(separator);
        if separator == " " && strip {
            *self.text_cache.borrow_mut() = Some(result.clone());
        }
        result
    }

    pub fn find_all(&self, names: &[&str], recursive: bool) -> Vec<Rc<Soup>> {
        let mut result = Vec::new();
        for child in &self.children {
            if let Child::Elem(node) = child {
                if names.contains(&node.name.as_str()) {
                    result.push(node.clone());
                }
                if recursive {
                    result.extend(node.find_all(names, true));
                }
            }
        }
        result
    }

    pub fn find_all_tr(&self) -> Vec<Rc<Soup>> {
        self.find_all(&["tr"], true)
    }

    pub fn cells(&self) -> Vec<Rc<Soup>> {
        self.find_all(&["td", "th"], false)
    }

    pub fn to_html(&self) -> String {
        if let Some(h) = self.html_cache.borrow().as_ref() {
            return h.clone();
        }
        let mut content = String::new();
        for child in &self.children {
            match child {
                Child::Text(t) => content.push_str(&substitute(t)),
                Child::Elem(node) => content.push_str(&node.to_html()),
            }
        }
        let html = if self.name == "[document]" {
            content
        } else {
            let mut attrs: Vec<&(String, String)> = self.attrs.iter().collect();
            attrs.sort_by(|a, b| a.0.cmp(&b.0));
            let mut attr_str = String::new();
            for (key, value) in attrs {
                attr_str.push(' ');
                attr_str.push_str(key);
                attr_str.push('=');
                attr_str.push_str(&quoted_attribute_value(value));
            }
            if VOID.contains(&self.name.as_str()) {
                format!("<{}{}/>", self.name, attr_str)
            } else {
                format!("<{}{}>{}</{}>", self.name, attr_str, content, self.name)
            }
        };
        *self.html_cache.borrow_mut() = Some(html.clone());
        html
    }
}

fn collect_strings(node: &Soup, strip: bool, out: &mut Vec<String>) {
    for child in &node.children {
        match child {
            Child::Text(t) => {
                let v = if strip { t.trim() } else { t.as_str() };
                if !v.is_empty() {
                    out.push(v.to_string());
                }
            }
            Child::Elem(e) => collect_strings(e, strip, out),
        }
    }
}

fn substitute(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(c),
        }
    }
    out
}

fn quoted_attribute_value(value: &str) -> String {
    let escaped = substitute(value);
    if value.contains('"') {
        format!("'{escaped}'")
    } else {
        format!("\"{escaped}\"")
    }
}

fn push_text(children: &mut Vec<Child>, text: String) {
    if let Some(Child::Text(prev)) = children.last_mut() {
        prev.push_str(&text);
    } else {
        children.push(Child::Text(text));
    }
}

fn normalize_ws_text(text: &str) -> String {
    if !text.trim().is_empty() {
        text.to_string()
    } else if text.contains('\n') {
        "\n".to_string()
    } else {
        " ".to_string()
    }
}

fn decode_entities(text: &str, xml_strict: bool) -> Option<String> {
    if !text.contains('&') {
        return Some(text.to_string());
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 1..];
        let Some(semi) = after.find(';') else {
            if xml_strict {
                return None;
            }
            out.push('&');
            rest = after;
            continue;
        };
        let ent = &after[..semi];
        let decoded: Option<String> = match ent {
            "amp" => Some("&".to_string()),
            "lt" => Some("<".to_string()),
            "gt" => Some(">".to_string()),
            "quot" => Some("\"".to_string()),
            "apos" => Some("'".to_string()),
            "nbsp" if !xml_strict => Some("\u{a0}".to_string()),
            _ => {
                if let Some(num) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                    u32::from_str_radix(num, 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                } else if let Some(num) = ent.strip_prefix('#') {
                    num.parse::<u32>()
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                } else {
                    None
                }
            }
        };
        match decoded {
            Some(d) => {
                out.push_str(&d);
                rest = &after[semi + 1..];
            }
            None => {
                if xml_strict {
                    return None;
                }
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    Some(out)
}

fn is_name_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')
}

/// 严格 XML 子集解析（对应 lxml 路径），失败返回 None。
fn parse_xml_strict(text: &str) -> Option<Rc<Soup>> {
    let bytes: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    // 栈：(name, attrs, children)
    struct Frame {
        name: String,
        attrs: Vec<(String, String)>,
        children: Vec<Child>,
    }
    let mut stack: Vec<Frame> = vec![Frame {
        name: "root".to_string(),
        attrs: Vec::new(),
        children: Vec::new(),
    }];
    let read_name = |pos: &mut usize| -> Option<String> {
        if *pos >= bytes.len() || !is_name_start(bytes[*pos]) {
            return None;
        }
        let start = *pos;
        *pos += 1;
        while *pos < bytes.len() && is_name_char(bytes[*pos]) {
            *pos += 1;
        }
        Some(bytes[start..*pos].iter().collect())
    };
    let skip_ws = |pos: &mut usize| {
        while *pos < bytes.len() && bytes[*pos].is_whitespace() {
            *pos += 1;
        }
    };
    while pos < bytes.len() {
        if bytes[pos] == '<' {
            pos += 1;
            if pos < bytes.len() && bytes[pos] == '/' {
                pos += 1;
                let name = read_name(&mut pos)?;
                skip_ws(&mut pos);
                if pos >= bytes.len() || bytes[pos] != '>' {
                    return None;
                }
                pos += 1;
                let frame = stack.pop()?;
                if frame.name != name {
                    return None;
                }
                let node = Rc::new(Soup::with_parts(
                    if frame.name == "root" && stack.is_empty() {
                        "[document]"
                    } else {
                        &frame.name
                    },
                    frame.attrs,
                    frame.children,
                ));
                if let Some(parent) = stack.last_mut() {
                    parent.children.push(Child::Elem(node));
                }
                if stack.is_empty() {
                    // root 已关闭，后续内容非法包裹时直接失败。
                    if pos != bytes.len() {
                        return None;
                    }
                    break;
                }
            } else if pos < bytes.len() && (bytes[pos] == '?' || bytes[pos] == '!') {
                return None;
            } else {
                let name = read_name(&mut pos)?;
                let mut attrs: Vec<(String, String)> = Vec::new();
                let self_close;
                loop {
                    skip_ws(&mut pos);
                    if pos >= bytes.len() {
                        return None;
                    }
                    if bytes[pos] == '>' {
                        pos += 1;
                        self_close = false;
                        break;
                    }
                    if bytes[pos] == '/' {
                        pos += 1;
                        if pos >= bytes.len() || bytes[pos] != '>' {
                            return None;
                        }
                        pos += 1;
                        self_close = true;
                        break;
                    }
                    let attr_name = read_name(&mut pos)?;
                    skip_ws(&mut pos);
                    if pos >= bytes.len() || bytes[pos] != '=' {
                        return None;
                    }
                    pos += 1;
                    skip_ws(&mut pos);
                    if pos >= bytes.len() || (bytes[pos] != '"' && bytes[pos] != '\'') {
                        return None;
                    }
                    let quote = bytes[pos];
                    pos += 1;
                    let start = pos;
                    while pos < bytes.len() && bytes[pos] != quote {
                        if bytes[pos] == '<' {
                            return None;
                        }
                        pos += 1;
                    }
                    if pos >= bytes.len() {
                        return None;
                    }
                    let raw_value: String = bytes[start..pos].iter().collect();
                    pos += 1;
                    let value = decode_entities(&raw_value, true)?;
                    if attrs.iter().any(|(k, _)| k == &attr_name) {
                        return None;
                    }
                    attrs.push((attr_name, value));
                }
                if self_close {
                    let node = Rc::new(Soup::with_parts(&name, attrs, Vec::new()));
                    stack.last_mut()?.children.push(Child::Elem(node));
                } else {
                    stack.push(Frame {
                        name,
                        attrs,
                        children: Vec::new(),
                    });
                }
            }
        } else {
            let start = pos;
            while pos < bytes.len() && bytes[pos] != '<' {
                pos += 1;
            }
            let raw: String = bytes[start..pos].iter().collect();
            let decoded = decode_entities(&raw, true)?;
            let frame = stack.last_mut()?;
            push_text(&mut frame.children, normalize_ws_text(&decoded));
        }
    }
    if stack.len() != 1 {
        return None;
    }
    let frame = stack.pop().unwrap();
    // 校验允许标签与属性（对应 convert 前的循环）。
    fn validate(node: &Soup) -> bool {
        let name_ok = node.name == "[document]" || XML_ALLOWED.contains(&node.name.as_str());
        if !name_ok {
            return false;
        }
        for (k, v) in &node.attrs {
            if BAD_ATTRS.contains(&k.as_str())
                || k.contains(':')
                || v.contains(['\n', '\r', '\t'])
            {
                return false;
            }
        }
        node.children
            .iter()
            .all(|c| matches!(c, Child::Text(_)) || validate_elem(c))
    }
    fn validate_elem(c: &Child) -> bool {
        match c {
            Child::Elem(e) => validate(e),
            Child::Text(_) => true,
        }
    }
    let root = Soup::with_parts("[document]", frame.attrs, frame.children);
    if !validate(&root) {
        return None;
    }
    Some(Rc::new(root))
}

/// HTML 栈解析器（对应 Parser 类，失败时仍返回已建树）。
fn parse_html_loose(text: &str) -> Rc<Soup> {
    let bytes: Vec<char> = text.chars().collect();
    let mut pos = 0usize;
    struct Frame {
        name: String,
        attrs: Vec<(String, String)>,
        children: Vec<Child>,
    }
    let mut stack: Vec<Frame> = vec![Frame {
        name: "[document]".to_string(),
        attrs: Vec::new(),
        children: Vec::new(),
    }];
    let read_name = |pos: &mut usize| -> String {
        let start = *pos;
        while *pos < bytes.len()
            && (bytes[*pos].is_ascii_alphanumeric() || matches!(bytes[*pos], '-' | '_' | ':' | '.'))
        {
            *pos += 1;
        }
        bytes[start..*pos].iter().collect::<String>().to_lowercase()
    };
    while pos < bytes.len() {
        if bytes[pos] == '<' && pos + 1 < bytes.len() {
            let next = bytes[pos + 1];
            if next == '!' || next == '?' {
                // 注释/声明/PI：跳过到 '>'（粗略）。
                while pos < bytes.len() && bytes[pos] != '>' {
                    pos += 1;
                }
                pos += 1;
                continue;
            }
            if next == '/' {
                pos += 2;
                let name = read_name(&mut pos);
                while pos < bytes.len() && bytes[pos] != '>' {
                    pos += 1;
                }
                pos += 1;
                if stack.len() > 1 && stack.last().unwrap().name == name {
                    let frame = stack.pop().unwrap();
                    let node = Rc::new(Soup::with_parts(&frame.name, frame.attrs, frame.children));
                    stack.last_mut().unwrap().children.push(Child::Elem(node));
                }
                continue;
            }
            if next.is_ascii_alphabetic() {
                pos += 1;
                let name = read_name(&mut pos);
                let mut attrs: Vec<(String, String)> = Vec::new();
                let mut self_close = false;
                while pos < bytes.len() {
                    while pos < bytes.len() && bytes[pos].is_whitespace() {
                        pos += 1;
                    }
                    if pos >= bytes.len() {
                        break;
                    }
                    if bytes[pos] == '>' {
                        pos += 1;
                        break;
                    }
                    if bytes[pos] == '/' {
                        if pos + 1 < bytes.len() && bytes[pos + 1] == '>' {
                            pos += 2;
                            self_close = true;
                            break;
                        }
                        pos += 1;
                        continue;
                    }
                    let attr_name = read_name(&mut pos);
                    if attr_name.is_empty() {
                        pos += 1;
                        continue;
                    }
                    while pos < bytes.len() && bytes[pos].is_whitespace() {
                        pos += 1;
                    }
                    let mut value = String::new();
                    if pos < bytes.len() && bytes[pos] == '=' {
                        pos += 1;
                        while pos < bytes.len() && bytes[pos].is_whitespace() {
                            pos += 1;
                        }
                        if pos < bytes.len() && (bytes[pos] == '"' || bytes[pos] == '\'') {
                            let quote = bytes[pos];
                            pos += 1;
                            let start = pos;
                            while pos < bytes.len() && bytes[pos] != quote {
                                pos += 1;
                            }
                            let raw: String = bytes[start..pos].iter().collect();
                            value = decode_entities(&raw, false).unwrap_or(raw);
                            pos += 1;
                        } else {
                            let start = pos;
                            while pos < bytes.len()
                                && !bytes[pos].is_whitespace()
                                && bytes[pos] != '>'
                            {
                                pos += 1;
                            }
                            let raw: String = bytes[start..pos].iter().collect();
                            value = decode_entities(&raw, false).unwrap_or(raw);
                        }
                    }
                    if !attrs.iter().any(|(k, _)| k == &attr_name) {
                        attrs.push((attr_name, value));
                    }
                }
                let is_void = VOID.contains(&name.as_str());
                if is_void || self_close {
                    let node = Rc::new(Soup::with_parts(&name, attrs, Vec::new()));
                    stack.last_mut().unwrap().children.push(Child::Elem(node));
                } else {
                    stack.push(Frame {
                        name,
                        attrs,
                        children: Vec::new(),
                    });
                }
                continue;
            }
        }
        // 文本。
        let start = pos;
        if bytes[pos] == '<' {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] != '<' {
            pos += 1;
        }
        let raw: String = bytes[start..pos].iter().collect();
        let decoded = decode_entities(&raw, false).unwrap_or(raw);
        let normalized = normalize_ws_text(&decoded);
        push_text(&mut stack.last_mut().unwrap().children, normalized);
    }
    // 关闭未闭合标签（BS4 容错行为近似）。
    while stack.len() > 1 {
        let frame = stack.pop().unwrap();
        let node = Rc::new(Soup::with_parts(&frame.name, frame.attrs, frame.children));
        stack.last_mut().unwrap().children.push(Child::Elem(node));
    }
    let frame = stack.pop().unwrap();
    Rc::new(Soup::with_parts("[document]", frame.attrs, frame.children))
}

/// 对应 `parse`。
pub fn parse(text: &str) -> Rc<Soup> {
    if text.contains("<!") || text.contains("<?") || text.contains('\r') {
        return parse_html_loose(text);
    }
    match parse_xml_strict(text) {
        Some(root) => root,
        None => parse_html_loose(text),
    }
}

/// 对应 `append_rows`（Node 路径）。
pub fn append_rows(previous: &Rc<Soup>, current: &Rc<Soup>, skip: usize) -> Rc<Soup> {
    let addition: Vec<Rc<Soup>> = current.find_all_tr().into_iter().skip(skip).collect();
    if addition.is_empty() {
        return previous.clone();
    }
    let prev_rows = previous.find_all_tr();
    if prev_rows.is_empty() {
        let mut containers = previous.find_all(&["tbody"], true);
        if containers.is_empty() {
            containers = previous.find_all(&["table"], true);
        }
        if containers.is_empty() {
            return previous.clone();
        }
        let target = containers.last().unwrap().clone();
        return append_into(previous, &target, &addition);
    }
    let target = prev_rows.last().unwrap().clone();
    append_into(previous, &target, &addition)
}

fn append_into(node: &Rc<Soup>, target: &Rc<Soup>, addition: &[Rc<Soup>]) -> Rc<Soup> {
    for (i, child) in node.children.iter().enumerate() {
        if let Child::Elem(e) = child {
            if Rc::ptr_eq(e, target) {
                let mut children: Vec<Child> = node
                    .children
                    .iter()
                    .map(|c| match c {
                        Child::Elem(x) => Child::Elem(x.clone()),
                        Child::Text(t) => Child::Text(t.clone()),
                    })
                    .collect();
                for row in addition {
                    children.push(Child::Elem(row.clone()));
                }
                return Rc::new(Soup::with_parts(&node.name, node.attrs.clone(), children));
            }
            let replaced = append_into(e, target, addition);
            if !Rc::ptr_eq(&replaced, e) {
                let mut children: Vec<Child> = Vec::with_capacity(node.children.len());
                for (j, c) in node.children.iter().enumerate() {
                    if j == i {
                        children.push(Child::Elem(replaced.clone()));
                    } else {
                        children.push(match c {
                            Child::Elem(x) => Child::Elem(x.clone()),
                            Child::Text(t) => Child::Text(t.clone()),
                        });
                    }
                }
                return Rc::new(Soup::with_parts(&node.name, node.attrs.clone(), children));
            }
        }
    }
    node.clone()
}
