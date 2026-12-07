//! Colours, fonts and the few widgets the window is made of.

use std::path::PathBuf;
use std::sync::Arc;

use chitra_enhance::job;
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontFamily, FontId, Response, RichText, Sense, Stroke,
    StrokeKind, Theme, ThemePreference, Ui, vec2,
};

#[derive(Clone, Copy)]
pub struct Palette {
    pub ground: Color32,
    pub panel: Color32,
    pub raised: Color32,
    pub hover: Color32,
    pub line: Color32,
    pub edge: Color32,
    pub text: Color32,
    pub muted: Color32,
    /// Filled things: buttons, the chosen step's number. Text on it is `on_accent`.
    pub accent: Color32,
    pub on_accent: Color32,
    /// The accent where it is text or a thin line.
    pub accent_text: Color32,
    pub bad: Color32,
    /// Behind pictures, in both themes: a picture is judged against dark.
    pub stage: Color32,
}

const fn rgb(v: u32) -> Color32 {
    Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

pub const DARK: Palette = Palette {
    ground: rgb(0x14171A),
    panel: rgb(0x1C2024),
    raised: rgb(0x262B31),
    hover: rgb(0x22272C),
    line: rgb(0x2B3137),
    edge: rgb(0x3A4249),
    text: rgb(0xEEF1F3),
    muted: rgb(0xA3ACB4),
    accent: rgb(0xF2B84B),
    on_accent: rgb(0x14171A),
    accent_text: rgb(0xF2B84B),
    bad: rgb(0xFF8A80),
    stage: rgb(0x0B0D0F),
};

pub const LIGHT: Palette = Palette {
    ground: rgb(0xF3F5F7),
    panel: rgb(0xFFFFFF),
    raised: rgb(0xFFF6E2),
    hover: rgb(0xE7EBEF),
    line: rgb(0xD8DEE4),
    edge: rgb(0xBCC5CE),
    text: rgb(0x16202A),
    muted: rgb(0x55616D),
    accent: rgb(0xF2B84B),
    on_accent: rgb(0x14171A),
    accent_text: rgb(0x855500),
    bad: rgb(0xB3261E),
    stage: rgb(0x22272C),
};

pub fn palette(ctx: &egui::Context) -> &'static Palette {
    match ctx.theme() {
        Theme::Dark => &DARK,
        Theme::Light => &LIGHT,
    }
}

fn visuals(p: &Palette, dark: bool) -> egui::Visuals {
    let mut v = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let r = CornerRadius::same(8);
    v.panel_fill = p.ground;
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1.0, p.edge);
    v.window_corner_radius = CornerRadius::same(12);
    v.menu_corner_radius = r;
    v.extreme_bg_color = if dark { p.stage } else { p.panel };
    v.faint_bg_color = p.hover;
    v.hyperlink_color = p.accent_text;
    v.selection.bg_fill = p.accent;
    v.selection.stroke = Stroke::new(1.0, p.on_accent);
    v.slider_trailing_fill = true;
    v.weak_text_color = Some(p.muted);
    let text = Stroke::new(1.0, p.text);
    let w = &mut v.widgets;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    w.noninteractive.fg_stroke = text;
    w.noninteractive.bg_fill = p.ground;
    for (s, fill, edge) in [
        (&mut w.inactive, p.panel, p.edge),
        (&mut w.hovered, p.hover, p.muted),
        (&mut w.active, p.raised, p.accent_text),
        (&mut w.open, p.raised, p.accent_text),
    ] {
        s.weak_bg_fill = fill;
        s.bg_stroke = Stroke::new(1.0, edge);
        s.fg_stroke = text;
        s.corner_radius = r;
        s.expansion = 0.0;
    }
    // Slider rails and check boxes.
    w.inactive.bg_fill = p.edge;
    w.hovered.bg_fill = p.muted;
    w.active.bg_fill = p.accent;
    v
}

/// The computer's own interface font, regular and semi-bold. Nothing is built in
/// besides egui's font, which is used when none of these is found.
fn system_fonts() -> Option<(egui::FontData, egui::FontData)> {
    let read = |p: &str| {
        std::fs::read(p)
            .ok()
            .filter(|b| b.len() > 1000)
            .map(egui::FontData::from_owned)
    };
    if cfg!(windows) {
        let dir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
        return Some((
            read(&format!("{dir}\\Fonts\\segoeui.ttf"))?,
            read(&format!("{dir}\\Fonts\\seguisb.ttf"))?,
        ));
    }
    // One file with every weight in it.
    let variable = [
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu[wdth,wght].ttf",
        "/usr/share/fonts/inter/InterVariable.ttf",
    ];
    if let Some(regular) = variable.iter().find_map(|p| read(p)) {
        let mut strong = regular.clone();
        strong.tweak.coords = egui::epaint::text::VariationCoords::new([(b"wght", 600.0)]);
        return Some((regular, strong));
    }
    Some((
        read("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")?,
        read("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")?,
    ))
}

fn strong_family() -> FontFamily {
    FontFamily::Name("strong".into())
}

fn fonts() -> egui::FontDefinitions {
    let mut f = egui::FontDefinitions::default();
    let fallback = f.families[&FontFamily::Proportional].clone();
    let mut strong = fallback.clone();
    if let Some((a, b)) = system_fonts() {
        f.font_data.insert("ui".into(), Arc::new(a));
        f.font_data.insert("ui-strong".into(), Arc::new(b));
        let mut regular = fallback;
        regular.insert(0, "ui".into());
        strong.insert(0, "ui-strong".into());
        f.families.insert(FontFamily::Proportional, regular);
    }
    f.families.insert(strong_family(), strong);
    f
}

/// Where the chosen theme is remembered.
fn theme_file() -> Option<PathBuf> {
    Some(job::models_dir()?.parent()?.join("window-theme.txt"))
}

pub fn parse_theme(s: &str) -> Option<ThemePreference> {
    match s.trim() {
        "dark" => Some(ThemePreference::Dark),
        "light" => Some(ThemePreference::Light),
        "system" => Some(ThemePreference::System),
        _ => None,
    }
}

pub fn choose_theme(ctx: &egui::Context, t: ThemePreference) {
    ctx.set_theme(t);
    let name = match t {
        ThemePreference::Dark => "dark",
        ThemePreference::Light => "light",
        ThemePreference::System => "system",
    };
    if let Some(f) = theme_file() {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        // Not being able to remember it is no reason to disturb anyone.
        let _ = std::fs::write(f, name);
    }
}

pub fn setup(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    ctx.set_visuals_of(Theme::Dark, visuals(&DARK, true));
    ctx.set_visuals_of(Theme::Light, visuals(&LIGHT, false));
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = vec2(8.0, 8.0);
        s.spacing.button_padding = vec2(14.0, 8.0);
        s.spacing.interact_size.y = 30.0;
        s.spacing.slider_rail_height = 4.0;
        s.spacing.icon_width = 18.0;
        s.spacing.window_margin = egui::Margin::same(16);
        s.spacing.combo_width = 120.0;
        for (style, size) in [
            (egui::TextStyle::Body, 14.0),
            (egui::TextStyle::Button, 14.0),
            (egui::TextStyle::Small, 12.0),
            (egui::TextStyle::Monospace, 12.5),
        ] {
            if let Some(f) = s.text_styles.get_mut(&style) {
                f.size = size;
            }
        }
        s.text_styles
            .insert(egui::TextStyle::Heading, FontId::new(20.0, strong_family()));
    });
    // CHITRA_GUI_THEME is for pictures of the window.
    let chosen = std::env::var("CHITRA_GUI_THEME")
        .ok()
        .or_else(|| std::fs::read_to_string(theme_file()?).ok());
    ctx.set_theme(
        chosen
            .as_deref()
            .and_then(parse_theme)
            .unwrap_or(ThemePreference::Dark),
    );
}

pub fn strong(text: impl Into<String>) -> RichText {
    RichText::new(text).family(strong_family())
}

pub fn note(ui: &mut Ui, text: impl Into<String>) {
    let p = palette(ui.ctx());
    ui.label(RichText::new(text).small().color(p.muted));
}

/// The one main button of the window.
pub fn primary(ui: &mut Ui, enabled: bool, text: &str) -> Response {
    let p = palette(ui.ctx());
    ui.add_enabled(
        enabled,
        egui::Button::new(strong(text).color(p.on_accent))
            .fill(p.accent)
            .stroke(Stroke::NONE)
            .min_size(vec2(110.0, 40.0)),
    )
}

pub fn ghost(ui: &mut Ui, enabled: bool, text: &str) -> Response {
    ui.add_enabled(
        enabled,
        egui::Button::new(text)
            .fill(Color32::TRANSPARENT)
            .min_size(vec2(0.0, 36.0)),
    )
}

/// A row of choices of which one is on.
pub fn choices<T: PartialEq + Clone>(ui: &mut Ui, value: &mut T, all: &[(T, &str)]) -> bool {
    let p = palette(ui.ctx());
    let mut changed = false;
    egui::Frame::new()
        .fill(p.hover)
        .corner_radius(10)
        .inner_margin(4)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.horizontal(|ui| {
                // In a row that fills up from the right, the last one comes first.
                let turned = ui.layout().prefer_right_to_left();
                for i in 0..all.len() {
                    let (v, name) = &all[if turned { all.len() - 1 - i } else { i }];
                    let on = v == value;
                    let text = if on {
                        strong(*name).color(p.on_accent)
                    } else {
                        RichText::new(*name).color(p.text)
                    };
                    let fill = if on { p.accent } else { Color32::TRANSPARENT };
                    let b = egui::Button::selectable(on, text)
                        .fill(fill)
                        .stroke(Stroke::NONE)
                        .corner_radius(7);
                    if ui.add(b).clicked() && !on {
                        *value = v.clone();
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// A name with its value, a slider under it and a line of help.
pub fn slide<N: egui::emath::Numeric>(
    ui: &mut Ui,
    name: &str,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
    shown: impl Fn(N) -> String,
    help: &str,
) -> Response {
    let p = palette(ui.ctx());
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        // Under the slider in code, above it on screen: the value is current.
        let top = ui.cursor().min;
        ui.add_space(20.0);
        ui.spacing_mut().slider_width = ui.available_width() - 4.0;
        let r = ui
            .scope(|ui| {
                ui.visuals_mut().selection.bg_fill = p.accent;
                ui.add(egui::Slider::new(value, range).show_value(false))
            })
            .inner;
        let body = egui::TextStyle::Body.resolve(ui.style());
        let dim = |c: Color32| {
            if ui.is_enabled() {
                c
            } else {
                c.gamma_multiply(0.5)
            }
        };
        ui.painter()
            .text(top, Align2::LEFT_TOP, name, body.clone(), dim(p.text));
        ui.painter().text(
            egui::pos2(ui.max_rect().right(), top.y),
            Align2::RIGHT_TOP,
            shown(*value),
            body,
            dim(p.accent_text),
        );
        if !help.is_empty() {
            note(ui, help);
        }
        r.widget_info(|| egui::WidgetInfo::slider(ui.is_enabled(), value.to_f64(), name));
        r
    })
    .inner
}

/// 0 is shown as "Off".
pub fn or_off(v: u32) -> String {
    if v == 0 { "Off".into() } else { v.to_string() }
}

pub fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(strong(text));
}

/// A card with a title and a line under it; `number` makes it a step.
pub fn card(ui: &mut Ui, number: Option<usize>, title: &str, sub: &str, on: bool) -> Response {
    let p = palette(ui.ctx());
    let wide = ui.available_width();
    let pad = 12.0;
    let left = if number.is_some() { 52.0 } else { pad };
    let enabled = ui.is_enabled();
    let dim = |c: Color32| if enabled { c } else { c.gamma_multiply(0.5) };
    let small = egui::TextStyle::Small.resolve(ui.style());
    let mut job = egui::text::LayoutJob::single_section(
        title.into(),
        egui::TextFormat::simple(FontId::new(14.0, strong_family()), dim(p.text)),
    );
    job.wrap = egui::text::TextWrapping::truncate_at_width(wide - left - pad);
    let name = ui.painter().layout_job(job);
    let line = ui
        .painter()
        .layout(sub.into(), small, dim(p.muted), wide - left - pad);
    let high = pad * 2.0 + name.size().y + 3.0 + line.size().y;
    let (rect, r) = ui.allocate_exact_size(vec2(wide, high), Sense::click());
    let fill = if on {
        p.raised
    } else if r.hovered() {
        p.hover
    } else {
        Color32::TRANSPARENT
    };
    let edge = if on || r.has_focus() {
        p.accent_text
    } else if number.is_some() {
        Color32::TRANSPARENT
    } else {
        p.edge
    };
    let paint = ui.painter();
    paint.rect(rect, 10, fill, Stroke::new(1.0, edge), StrokeKind::Inside);
    if let Some(n) = number {
        let c = egui::pos2(rect.left() + 26.0, rect.center().y);
        let (dot, ink) = if on {
            (p.accent, p.on_accent)
        } else {
            (p.line, p.text)
        };
        paint.circle_filled(c, 14.0, dim(dot));
        paint.text(
            c,
            Align2::CENTER_CENTER,
            n,
            FontId::new(13.0, strong_family()),
            dim(ink),
        );
    }
    let at = rect.min + vec2(left, pad);
    let below = at + vec2(0.0, name.size().y + 3.0);
    paint.galley(at, name, p.text);
    paint.galley(below, line, p.muted);
    r.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, enabled, on, title));
    r.on_hover_cursor(egui::CursorIcon::PointingHand)
}
