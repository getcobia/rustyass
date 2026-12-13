// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shaping with HarfRust, and the bidirectional algorithm's levels and reordering.

use std::ops::Range;

use harfrust::{
    Buffer, Direction, Feature, FontFuncs, GlyphId, Language, Script, ShapeOptions, ShapePlan, ShaperFont, Tag,
};
use rustc_hash::FxHashMap;
use skrifa::MetadataProvider;
use skrifa::charmap::Charmap;
use skrifa::instance::{LocationRef, Size};
use skrifa::metrics::GlyphMetrics;
use skrifa::raw::{FontRef, TableProvider};
use unicode_bidi::{BidiClass, BidiInfo, Level, bidi_class};

use crate::font::Face;

/// A shaped glyph, in 26.6 at the size outlines are loaded at.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shaped {
    pub cluster: usize,
    pub glyph: u32,
    pub x_advance: i32,
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
}

#[derive(Clone, PartialEq, Eq, Hash, Default)]
struct ShapeKey {
    face: u64,
    rtl: bool,
    script: Option<Script>,
    language: Option<String>,
    flags: [bool; 3],
    pre: Option<u32>,
    post: Option<u32>,
    text: Vec<u32>,
}

const SHAPE_CACHE_LIMIT: usize = 4096;

pub(crate) struct Shaper {
    buffer: Option<Buffer>,
    scripts: FxHashMap<u32, Option<Script>>,
    /// Making a plan each time was most of shaping.
    plans: FxHashMap<PlanKey, ShapePlan>,
    cache: FxHashMap<ShapeKey, Vec<Shaped>>,
    key_buf: ShapeKey,
}

/// A face, direction, script, language and features (vertical, kerning, ligatures).
type PlanKey = (u64, Direction, Option<Script>, Option<Language>, [bool; 3]);

/// Metrics as libass hands them to HarfBuzz: advances rounded to whole pixels.
struct Metrics<'a> {
    face: &'a Face,
    font: FontRef<'a>,
    charmap: Charmap<'a>,
    glyph_metrics: GlyphMetrics<'a>,
    vertical: bool,
}

impl<'a> Metrics<'a> {
    fn new(face: &'a Face, vertical: bool) -> Self {
        let font = face.font();
        let charmap = font.charmap();
        let glyph_metrics = font.glyph_metrics(Size::unscaled(), LocationRef::default());
        Metrics { face, font, charmap, glyph_metrics, vertical }
    }
}

impl FontFuncs for Metrics<'_> {
    fn nominal_glyph(&self, _: &ShaperFont, c: u32) -> Option<GlyphId> {
        let g = self.charmap.map(c)?.to_u32();
        (g != 0).then(|| GlyphId::new(g))
    }

    fn glyph_h_advance(&self, _: &ShaperFont, glyph: GlyphId) -> i32 {
        let gid = skrifa::GlyphId::new(glyph.to_u32());
        let units = if self.vertical {
            self.font
                .vmtx()
                .ok()
                .and_then(|v| v.advance(gid))
                .map(|a| a as f64)
                .unwrap_or(self.face.asc + self.face.desc)
        } else {
            self.glyph_metrics.advance_width(gid).unwrap_or(0.0) as f64
        };
        ((units * self.face.scale()).round() * 64.0) as i32
    }
}

pub(crate) struct Run<'a> {
    pub text: &'a [u32],
    pub range: Range<usize>,
    pub rtl: bool,
    pub script: Option<Script>,
    pub language: Option<&'a str>,
    pub kerning: bool,
    pub ligatures: bool,
    pub vertical: bool,
    /// Whether the characters just outside the run are shaping context for it.
    pub context: (bool, bool),
}

impl Shaper {
    pub fn new() -> Shaper {
        Shaper {
            buffer: Some(Buffer::new()),
            scripts: FxHashMap::default(),
            plans: FxHashMap::default(),
            cache: FxHashMap::default(),
            key_buf: ShapeKey::default(),
        }
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }

    /// The character's script, None when it takes its neighbours' (common or inherited).
    pub fn script(&mut self, c: u32) -> Option<Script> {
        if let Some(&s) = self.scripts.get(&c) {
            return s;
        }

        let mut buf = self.buffer.take().unwrap_or_default();
        buf.clear();
        buf.push(c, 0);
        buf.guess_segment_properties();
        let s = buf.script();
        buf.clear();
        self.buffer = Some(buf);
        self.scripts.insert(c, s);
        s
    }

    pub fn shape(&mut self, face: &Face, run: &Run) -> &[Shaped] {
        let (start, end) = (run.range.start, run.range.end);
        let pre = (run.context.0 && start > 0).then(|| run.text[start - 1]);
        let post = (run.context.1 && end < run.text.len()).then(|| run.text[end]);

        self.key_buf.face = face.uid;
        self.key_buf.rtl = run.rtl;
        self.key_buf.script = run.script;
        match (&mut self.key_buf.language, run.language) {
            (Some(buf), Some(lang)) => {
                buf.clear();
                buf.push_str(lang);
            },
            (slot, lang) => *slot = lang.map(str::to_string),
        }
        self.key_buf.flags = [run.vertical, run.kerning, run.ligatures];
        self.key_buf.pre = pre;
        self.key_buf.post = post;
        self.key_buf.text.clear();
        self.key_buf.text.extend_from_slice(&run.text[start..end]);

        if self.cache.contains_key(&self.key_buf) {
            return self.cache.get(&self.key_buf).unwrap().as_slice();
        }

        let mut buf = self.buffer.take().unwrap_or_default();
        buf.clear();

        if let Some(c) = pre {
            buf.set_pre_context_codepoints(&[c]);
        }

        if let Some(c) = post {
            buf.set_post_context_codepoints(&[c]);
        }

        for (i, &c) in run.text[start..end].iter().enumerate() {
            buf.push(c, i as u32);
        }

        buf.set_direction(if run.rtl { Direction::RightToLeft } else { Direction::LeftToRight });
        buf.set_script(run.script);
        buf.set_language(run.language.and_then(|l| l.parse::<Language>().ok()));
        buf.guess_segment_properties();

        let vertical = run.vertical as u32;
        let liga = run.ligatures as u32;

        let features = [
            Feature::new(Tag::new(b"vert"), vertical, ..),
            Feature::new(Tag::new(b"vkna"), vertical, ..),
            Feature::new(Tag::new(b"kern"), run.kerning as u32, ..),
            Feature::new(Tag::new(b"liga"), liga, ..),
            Feature::new(Tag::new(b"clig"), liga, ..),
        ];

        let upem = face.upem();
        let scale = (upem * face.scale() * 64.0).round() as i32;
        let metrics = Metrics::new(face, run.vertical);
        let font = ShaperFont::new(&face.shaping).with_scale(scale).with_font_funcs(Some(&metrics));
        let key = (
            face.uid,
            buf.direction(),
            buf.script(),
            buf.language().cloned(),
            [run.vertical, run.kerning, run.ligatures],
        );
        let plan = self
            .plans
            .entry(key)
            .or_insert_with(|| ShapePlan::new(&face.shaping, buf.direction(), buf.script(), buf.language(), &features));
        let mut out = Vec::new();

        if harfrust::shape(&font, &mut buf, ShapeOptions::new().plan(Some(plan)).features(&features)).is_ok() {
            out.reserve(buf.glyph_infos().len());
            for (info, pos) in buf.glyph_infos().iter().zip(buf.glyph_positions()) {
                out.push(Shaped {
                    cluster: info.cluster as usize,
                    glyph: info.glyph_id,
                    x_advance: pos.x_advance,
                    y_advance: pos.y_advance,
                    x_offset: pos.x_offset,
                    y_offset: pos.y_offset,
                });
            }
        }

        buf.clear();
        self.buffer = Some(buf);

        if self.cache.len() >= SHAPE_CACHE_LIMIT {
            self.cache.clear();
        }

        let k = self.key_buf.clone();
        self.cache.entry(k).or_insert(out).as_slice()
    }
}

/// Embedding levels of a stretch of text, its paragraph being left to right unless `auto`.
pub(crate) fn levels(text: &[u32], auto: bool) -> (Vec<u8>, u8) {
    if !auto && text.iter().all(|&c| c < 0x0590) {
        return (vec![0; text.len()], 0);
    }

    let s: String = text.iter().map(|&c| char::from_u32(c).unwrap_or('\u{FFFD}')).collect();
    let info = BidiInfo::new(&s, if auto { None } else { Some(Level::ltr()) });
    let base = info.paragraphs.first().map(|p| p.level.number()).unwrap_or(0);
    let levels = s.char_indices().map(|(i, _)| info.levels[i].number()).collect();
    (levels, base)
}

pub(crate) fn is_paragraph_separator(c: u32) -> bool {
    c >= 0x0A && char::from_u32(c).is_some_and(|c| bidi_class(c) == BidiClass::B)
}

/// Visual order of a line, given its characters' levels: whitespace at the end goes back to the
/// paragraph's level, then runs are reversed from the highest level down.
pub(crate) fn reorder(text: &[u32], levels: &[u8], base: u8, out: &mut [usize]) {
    let n = text.len();

    for (i, o) in out.iter_mut().enumerate() {
        *o = i;
    }

    if base == 0 && levels.iter().all(|&l| l == 0) {
        return;
    }

    let mut lv = levels.to_vec();
    let class = |c: u32| char::from_u32(c).map(bidi_class).unwrap_or(BidiClass::ON);
    let mut trailing = true;

    for i in (0..n).rev() {
        let c = class(text[i]);

        match c {
            BidiClass::S | BidiClass::B => {
                lv[i] = base;
                trailing = true;
            },
            BidiClass::WS | BidiClass::FSI | BidiClass::LRI | BidiClass::RLI | BidiClass::PDI if trailing => {
                lv[i] = base;
            },
            _ => trailing = false,
        }
    }

    let max = lv.iter().copied().max().unwrap_or(0);
    let min_odd = lv.iter().copied().filter(|l| l % 2 == 1).min().unwrap_or(max + 1);

    let mut level = max;

    while level >= min_odd && level > 0 {
        let mut i = 0;

        while i < n {
            if lv[i] >= level {
                let start = i;

                while i < n && lv[i] >= level {
                    i += 1;
                }

                out[start..i].reverse();
                lv[start..i].reverse();
            } else {
                i += 1;
            }
        }

        level -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorders_hebrew() {
        let text: Vec<u32> = "ab \u{05D0}\u{05D1} c".chars().map(|c| c as u32).collect();
        let (levels, base) = levels(&text, false);
        assert_eq!(base, 0);
        assert_eq!(&levels[..3], &[0, 0, 0]);
        assert_eq!(levels[3], 1);

        let mut order = vec![0; text.len()];
        reorder(&text, &levels, base, &mut order);
        assert_eq!(order, vec![0, 1, 2, 4, 3, 5, 6]);
    }
}
