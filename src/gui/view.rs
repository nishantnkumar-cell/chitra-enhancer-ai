//! The middle of the window: a picture, or the original and the result with a
//! line between them that can be dragged.

use std::path::Path;

use eframe::egui::{
    self, Align2, Color32, ColorImage, Pos2, Rect, Sense, Stroke, TextureHandle, Ui, Vec2, pos2,
    vec2,
};
use image::RgbImage;

use crate::theme::palette;

pub struct View {
    /// Where the line is, 0..1 of the stage.
    split: f32,
    /// Screen pixels per result pixel; None fits the picture to the stage.
    zoom: Option<f32>,
    /// The point of the picture (0..1) in the middle of the stage.
    middle: Pos2,
    dragging_line: bool,
}

impl Default for View {
    fn default() -> View {
        View {
            split: 0.5,
            zoom: None,
            middle: pos2(0.5, 0.5),
            dragging_line: false,
        }
    }
}

/// Small enough for the graphics card.
fn fit(ctx: &egui::Context, img: RgbImage) -> RgbImage {
    let most = ctx.input(|i| i.max_texture_side).min(8192) as u32;
    let (w, h) = img.dimensions();
    if w.max(h) <= most {
        return img;
    }
    let s = f64::from(most) / f64::from(w.max(h));
    let side = |v: u32| ((f64::from(v) * s) as u32).clamp(1, most);
    image::imageops::resize(
        &img,
        side(w),
        side(h),
        image::imageops::FilterType::Triangle,
    )
}

/// The picture as it will be with this much brightness added.
pub fn brighter(img: &RgbImage, strength: u32) -> RgbImage {
    let mut out = img.clone();
    if strength == 0 {
        return out;
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let size = (img.as_raw().len() / 3).div_ceil(cores).max(1) * 3;
    std::thread::scope(|s| {
        for part in out.as_mut().chunks_mut(size) {
            s.spawn(move || {
                for p in part.as_chunks_mut::<3>().0 {
                    let c = p.map(|v| f32::from(v) / 255.0);
                    let c = chitra_enhance::photo::brighter(c, strength);
                    *p = c.map(|v| (v * 255.0).round() as u8);
                }
            });
        }
    });
    out
}

pub fn texture(ctx: &egui::Context, name: &str, img: RgbImage) -> TextureHandle {
    let img = fit(ctx, img);
    let size = [img.width() as usize, img.height() as usize];
    let options = egui::TextureOptions::LINEAR;
    ctx.load_texture(name, ColorImage::from_rgb(size, img.as_raw()), options)
}

pub fn load(ctx: &egui::Context, name: &str, file: &Path) -> Option<TextureHandle> {
    Some(texture(ctx, name, image::open(file).ok()?.into_rgb8()))
}

/// The left half and the right half of a before/after picture.
pub fn load_halves(ctx: &egui::Context, file: &Path) -> Option<(TextureHandle, TextureHandle)> {
    let img = image::open(file).ok()?.into_rgb8();
    let (w, h) = (img.width() / 2, img.height());
    let half = |x| image::imageops::crop_imm(&img, x, 0, w, h).to_image();
    Some((
        texture(ctx, "before", half(0)),
        texture(ctx, "after", half(w)),
    ))
}

fn tag(ui: &Ui, at: Pos2, align: Align2, text: &str) {
    let ink = Color32::from_rgb(0xEE, 0xF1, 0xF3);
    let font = egui::TextStyle::Small.resolve(ui.style());
    let g = ui.painter().layout_no_wrap(text.into(), font, ink);
    let r = align.anchor_size(at, g.size() + vec2(20.0, 12.0));
    ui.painter()
        .rect_filled(r, 6, Color32::from_rgba_unmultiplied(0x14, 0x17, 0x1A, 225));
    ui.painter().galley(r.min + vec2(10.0, 6.0), g, ink);
}

/// Shows `before`, and `after` to the right of the line. `marked` is drawn as a
/// frame on the picture (0..1). A click is returned as a place in the picture.
pub fn show(
    ui: &mut Ui,
    v: &mut View,
    size: Vec2,
    before: &TextureHandle,
    after: Option<&TextureHandle>,
    marked: Option<Rect>,
) -> Option<Pos2> {
    let p = palette(ui.ctx());
    let (stage, r) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let paint = ui.painter().with_clip_rect(stage);
    paint.rect_filled(stage, 12, p.stage);
    let full = after.unwrap_or(before).resolution_vec2();
    let scale = match v.zoom {
        None => (stage.width() / full.x).min(stage.height() / full.y),
        Some(z) => z / ui.ctx().pixels_per_point(),
    };
    let shown = full * scale;
    // Nothing to look at beyond the edges.
    let keep = |middle: f32, shown: f32, stage: f32| {
        let half = (stage / shown / 2.0).min(0.5);
        middle.clamp(half, 1.0 - half)
    };
    let line_x = stage.left() + stage.width() * v.split;
    let near = |q: Pos2| after.is_some() && (q.x - line_x).abs() < 14.0;
    if r.drag_started() {
        let from = ui.input(|i| i.pointer.press_origin());
        v.dragging_line = from.is_some_and(near) || (after.is_some() && v.zoom.is_none());
    }
    if r.dragged() {
        if v.dragging_line {
            if let Some(q) = r.interact_pointer_pos() {
                v.split = ((q.x - stage.left()) / stage.width()).clamp(0.0, 1.0);
            }
        } else {
            v.middle -= r.drag_delta() / shown;
        }
    }
    v.middle.x = keep(v.middle.x, shown.x, stage.width());
    v.middle.y = keep(v.middle.y, shown.y, stage.height());
    if let Some(q) = r.hover_pos() {
        if near(q) || (r.dragged() && v.dragging_line) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        } else if v.zoom.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
    }
    let at = Rect::from_min_size(stage.center() - v.middle.to_vec2() * shown, shown);
    let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    paint.image(before.id(), at, whole, Color32::WHITE);
    if let Some(after) = after {
        let x = stage.left() + stage.width() * v.split;
        let right = Rect::from_min_max(pos2(x, stage.top()), stage.max);
        ui.painter()
            .with_clip_rect(right)
            .image(after.id(), at, whole, Color32::WHITE);
        paint.vline(x, stage.y_range(), Stroke::new(2.0, p.accent));
        paint.circle_filled(pos2(x, stage.center().y), 9.0, p.accent);
        tag(
            ui,
            stage.left_top() + vec2(14.0, 14.0),
            Align2::LEFT_TOP,
            "Original",
        );
        tag(
            ui,
            stage.right_top() + vec2(-14.0, 14.0),
            Align2::RIGHT_TOP,
            "Enhanced",
        );
    }
    let place = |q: Pos2| at.min + q.to_vec2() * shown;
    if let Some(m) = marked {
        paint.rect_stroke(
            Rect::from_min_max(place(m.min), place(m.max)),
            2,
            Stroke::new(2.0, p.accent),
            egui::StrokeKind::Outside,
        );
    }
    r.clicked()
        .then(|| r.interact_pointer_pos())
        .flatten()
        .filter(|q| at.contains(*q))
        .map(|q| ((q - at.min) / shown).to_pos2())
}

/// Fit, 1:1 and 2:1.
pub fn zoom_buttons(ui: &mut Ui, v: &mut View) {
    crate::theme::choices(
        ui,
        &mut v.zoom,
        &[(None, "Fit"), (Some(1.0), "1:1"), (Some(2.0), "2:1")],
    );
}
