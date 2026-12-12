//! What is drawn: the bar at the top, the steps, the middle, the options of the
//! chosen step and the bar at the bottom.

use chitra_enhance::{flashvsr, options};
use eframe::egui::{Align, Frame, Layout, Margin, Panel, ScrollArea, Stroke, ThemePreference, Ui};
use eframe::egui::{pos2, vec2};

use super::*;
use crate::theme::{card, choices, ghost, heading, note, or_off, palette, primary, slide, strong};

/// Something to do after drawing, when nothing is borrowed any more.
#[derive(Default)]
struct Todo {
    open_video: Option<PathBuf>,
    add_pictures: Vec<PathBuf>,
    picture: Option<usize>,
    use_offer: Option<usize>,
}

/// A row with a name on the left and a control on the right.
fn row(ui: &mut Ui, name: &str, control: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.set_min_height(34.0);
        ui.label(name);
        ui.with_layout(Layout::right_to_left(Align::Center), control);
    });
}

fn combo(ui: &mut Ui, id: &str, value: &mut String, all: &[(&str, &str)]) {
    let shown = all
        .iter()
        .find(|(v, _)| v == value)
        .map_or(value.as_str(), |(_, n)| n)
        .to_string();
    egui::ComboBox::from_id_salt(id)
        .selected_text(shown)
        .truncate()
        .show_ui(ui, |ui| {
            for (v, name) in all {
                ui.selectable_value(value, v.to_string(), *name);
            }
        });
}

/// A list to choose a model from that takes what is left of the row, however
/// long the names are.
fn model_list(ui: &mut Ui, id: &str, value: &mut Option<PathBuf>, none: &str, all: &[PathBuf]) {
    let p = palette(ui.ctx());
    let chosen = value
        .as_deref()
        .map_or((none.to_string(), ""), steps::model_name);
    // The width is only a minimum, so the text is cut to fit.
    egui::ComboBox::from_id_salt(id)
        .selected_text(chosen.0)
        .width(ui.available_width())
        .truncate()
        .show_ui(ui, |ui| {
            for m in all {
                let (name, what) = steps::model_name(m);
                let same = |q: &&PathBuf| steps::model_name(q).0 == name;
                // Two files with the same name: say which is which.
                let what = if all.iter().filter(same).count() > 1 {
                    m.file_name().unwrap_or_default().to_string_lossy()
                } else {
                    what.into()
                };
                let on = value.as_ref() == Some(m);
                let what = RichText::new(what).small().color(p.muted);
                let r = ui.add(egui::Button::selectable(on, (name, what)));
                if r.on_hover_text(m.display().to_string()).clicked() {
                    *value = Some(m.clone());
                }
            }
            ui.selectable_value(value, None, none);
        });
}

/// A model choice: pick from the library, or any other .onnx file.
fn model_pick(ui: &mut Ui, label: &str, value: &mut Option<PathBuf>, library: &[PathBuf]) {
    ui.label(label);
    ui.horizontal(|ui| {
        // The button first, so that the list cannot push it out.
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Other…").clicked()
                && let Some(p) = pick_file(label, &["onnx"])
            {
                *value = Some(p);
            }
            let mut all = library.to_vec();
            all.extend(value.clone().filter(|v| !library.contains(v)));
            model_list(ui, label, value, "None", &all);
        });
    });
}

impl App {
    pub(super) fn draw(&mut self, root: &mut Ui) {
        let p = palette(root.ctx());
        let line = Stroke::new(1.0, p.line);
        let mut todo = Todo::default();
        root.visuals_mut().widgets.noninteractive.bg_stroke = line;
        let ctx = root.ctx().clone();

        Panel::top("header")
            .frame(
                Frame::new()
                    .fill(p.ground)
                    .inner_margin(Margin::symmetric(20, 12)),
            )
            .show(root, |ui| self.header(ui, &mut todo));
        Panel::bottom("footer")
            .frame(
                Frame::new()
                    .fill(p.panel)
                    .inner_margin(Margin::symmetric(20, 12)),
            )
            .show(root, |ui| self.footer(ui));
        // A picture is one step: everything is on the right.
        if !self.picture {
            Panel::left("steps")
                .exact_size(270.0)
                .resizable(false)
                .frame(
                    Frame::new()
                        .fill(p.ground)
                        .inner_margin(Margin::symmetric(14, 18)),
                )
                .show(root, |ui| {
                    ScrollArea::vertical().show(ui, |ui| self.steps_panel(ui));
                });
        }
        Panel::right("options")
            .exact_size(340.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(p.ground)
                    .inner_margin(Margin::symmetric(20, 18)),
            )
            .show(root, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 10.0;
                    ui.add_enabled_ui(self.run.is_none(), |ui| {
                        if self.picture {
                            self.picture_panel(ui);
                        } else {
                            ui.heading(self.sc.step.name());
                            self.options_panel(ui);
                        }
                    });
                });
            });
        egui::CentralPanel::default()
            .frame(Frame::new().fill(p.ground).inner_margin(20))
            .show(root, |ui| {
                if self.picture {
                    self.picture_middle(ui, &mut todo);
                } else {
                    self.video_middle(ui, &mut todo);
                }
            });
        self.settings_window(&ctx);
        self.details_window(&ctx);

        if let Some(f) = todo.open_video {
            self.open_video(&ctx, f);
        }
        if !todo.add_pictures.is_empty() {
            self.add_pictures(&ctx, &todo.add_pictures);
        }
        if let Some(n) = todo.picture {
            self.choose_picture(&ctx, n);
        }
        if let Some(n) = todo.use_offer
            && let Some(o) = self.sc.offers.as_ref().and_then(|f| f.offers.get(n))
        {
            let (a, b) = self.sc.offer_models.clone();
            self.sc.s.apply(&o.choice.settings, a, b);
            // The samples were made without these.
            self.sc.s.sharpen = 0;
            self.sc.s.ai_sharpen = 0;
            self.sc.s.ai_strength = 100;
            self.sc.note = format!(
                "\"{}\" filled in. Change anything you like.",
                o.choice.title
            );
            self.sc.offers = None;
            self.sc.offers_tex = None;
        }
    }

    fn header(&mut self, ui: &mut Ui, todo: &mut Todo) {
        let p = palette(ui.ctx());
        let idle = self.run.is_none();
        ui.horizontal(|ui| {
            ui.set_min_height(40.0);
            ui.label(strong("Chitra Enhancer").size(18.0));
            ui.add_space(14.0);
            let mut picture = self.picture;
            ui.add_enabled_ui(idle, |ui| {
                choices(ui, &mut picture, &[(false, "Video"), (true, "Photo")]);
            })
            .response
            .on_disabled_hover_text("Wait for the job to finish, or stop it");
            self.show_screen(picture);
            ui.add_space(10.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ghost(ui, true, "Settings").clicked() {
                    self.show_settings = !self.show_settings;
                }
                let dark = ui.ctx().theme() == egui::Theme::Dark;
                let (name, next) = if dark {
                    ("Light", ThemePreference::Light)
                } else {
                    ("Dark", ThemePreference::Dark)
                };
                if ghost(ui, true, name)
                    .on_hover_text("Switch between the light and the dark look")
                    .clicked()
                {
                    theme::choose_theme(ui.ctx(), next);
                }
                ui.add_enabled_ui(idle, |ui| self.open_menu(ui, todo));
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let full = self.sc.s.input.display().to_string();
                    ui.add(
                        egui::Label::new(RichText::new(self.about_file()).color(p.muted))
                            .truncate(),
                    )
                    .on_hover_text(full);
                });
            });
        });
    }

    fn about_file(&self) -> String {
        let sc = &self.sc;
        let Some(name) = sc.s.input.file_name() else {
            return match sc.s.input.as_os_str().is_empty() {
                true => String::new(),
                false => sc.s.input.display().to_string(),
            };
        };
        let mut t = name.to_string_lossy().into_owned();
        if let Some(f) = &sc.facts {
            let kind = if f.interlaced { ", interlaced" } else { "" };
            t += &format!(
                ", {} × {}{kind}, {}",
                f.width,
                f.height,
                steps::clock(f.seconds)
            );
        }
        if let Some(f) = &sc.photo {
            t += &format!(", {} × {}", f.pixels.width(), f.pixels.height());
        }
        if sc.pictures.len() > 1 {
            t += &format!(", {} of {}", sc.current + 1, sc.pictures.len());
        }
        t
    }

    fn open_menu(&mut self, ui: &mut Ui, todo: &mut Todo) {
        if self.picture {
            if !self.sc.pictures.is_empty() && ghost(ui, true, "Clear").clicked() {
                self.clear_pictures();
            }
            if ghost(ui, true, "Add a folder…").clicked()
                && let Some(d) = pick_folder("Choose a folder of pictures")
            {
                // Results of a whole folder do not get mixed in with the originals.
                if self.sc.pictures.is_empty() && self.sc.folder.is_none() {
                    self.sc.folder = Some(job::default_output(&d));
                }
                todo.add_pictures = vec![d];
            }
            if ghost(ui, true, "Add photos…").clicked()
                && let Some(v) = rfd::FileDialog::new()
                    .set_title("Choose pictures")
                    .add_filter(
                        "Pictures",
                        &[
                            "jpg", "jpeg", "png", "webp", "bmp", "gif", "tif", "tiff", "jxl",
                        ],
                    )
                    .pick_files()
            {
                todo.add_pictures = v;
            }
        } else {
            ui.menu_button("DVD or folder", |ui| {
                if ui
                    .button("DVD image…")
                    .on_hover_text("An .iso of a disc without copy protection")
                    .clicked()
                {
                    todo.open_video = pick_file("Choose a DVD image", &["iso", "img"]);
                    ui.close();
                }
                if ui
                    .button("DVD drive, or a folder…")
                    .on_hover_text(
                        "A drive or folder with VIDEO_TS, or a folder: every video and picture in it is done",
                    )
                    .clicked()
                {
                    todo.open_video = pick_folder("Choose a folder or disc");
                    ui.close();
                }
            });
            if ghost(ui, true, "Open video…").clicked() {
                todo.open_video = pick_file("Choose a video", &[]);
            }
        }
    }

    fn steps_panel(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 6.0;
        note(ui, "Steps, in order");
        for (n, step) in steps::VIDEO.iter().enumerate() {
            let sub = steps::summary(*step, &self.sc.s);
            if card(ui, Some(n + 1), step.name(), &sub, self.sc.step == *step).clicked() {
                self.sc.step = *step;
            }
        }
        if self.sc.s.input.as_os_str().is_empty() {
            return;
        }
        ui.add_space(8.0);
        ui.separator();
        let idle = self.run.is_none();
        if let Some(r) = &self.sc.report {
            ui.label(strong("Suggested for this video"));
            for line in &r.reasons {
                note(ui, line.as_str());
            }
            if !r.notes.is_empty() {
                egui::CollapsingHeader::new(RichText::new("Also seen").small()).show(ui, |ui| {
                    for line in &r.notes {
                        note(ui, line.as_str());
                    }
                });
            }
            if ghost(ui, idle, "Use suggestions").clicked() {
                self.use_suggestions();
            }
        } else if self.sc.report_rx.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                note(ui, "Looking at a few places in the video…");
            });
        }
        let one =
            self.sc.s.input.is_file() || chitra_enhance::disc::source(&self.sc.s.input).is_some();
        if one
            && self.sc.s.title.as_deref() != Some("all")
            && ghost(ui, idle, "Compare 3 ways")
                .on_hover_text(
                    "Restores a short sample in three ways on this computer, shows them and how \
                     long each would take, and lets you choose",
                )
                .clicked()
        {
            self.find_options(&ui.ctx().clone());
        }
    }

    fn options_panel(&mut self, ui: &mut Ui) {
        match self.sc.step {
            Step::Extract => self.video_extract(ui),
            Step::Transform => self.video_transform(ui),
            Step::Convert => self.convert(ui),
            Step::Finish => self.finish(ui),
            Step::Save => self.video_save(ui),
        }
    }

    fn video_extract(&mut self, ui: &mut Ui) {
        let before = self.sc.s.title.clone();
        let s = &mut self.sc.s;
        if !self.sc.titles.is_empty() {
            let name = |n: &Option<String>| match n.as_deref() {
                None => "The longest".to_string(),
                Some("all") => "All, into a folder".to_string(),
                Some(n) => format!("Title {n}"),
            };
            row(ui, "DVD title", |ui| {
                egui::ComboBox::from_id_salt("title")
                    .selected_text(name(&s.title))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut s.title, None, "The longest");
                        for (n, secs) in &self.sc.titles {
                            ui.selectable_value(
                                &mut s.title,
                                Some(n.to_string()),
                                format!("Title {n}, {}", steps::clock(*secs)),
                            );
                        }
                        ui.selectable_value(&mut s.title, Some("all".into()), "All, into a folder");
                    });
            });
        }
        row(ui, "Deinterlace", |ui| {
            combo(
                ui,
                "deinterlace",
                &mut s.deinterlace,
                &[("auto", "If needed"), ("on", "Always"), ("off", "Never")],
            );
        });
        note(
            ui,
            "Tape and DVD store half-pictures. Choose Always if you still see comb-like teeth on moving edges.",
        );
        ui.add_enabled_ui(s.deinterlace != "off", |ui| {
            row(ui, "Method", |ui| {
                combo(
                    ui,
                    "deinterlacer",
                    &mut s.deinterlacer,
                    &[
                        ("auto", "Best installed"),
                        ("qtgmc", "QTGMC, steadier"),
                        ("bwdif", "bwdif, fast"),
                    ],
                );
            });
            if !chitra_enhance::qtgmc::usual_python().is_some_and(|p| p.exists()) {
                note(ui, "QTGMC is an optional extra and is not installed. The README says how to add it.");
            }
            ui.checkbox(&mut s.double_rate, "Keep all the motion");
        });
        note(
            ui,
            "50 or 60 pictures a second instead of 25 or 30. Takes twice as long.",
        );
        let mut crop = s.crop.is_some();
        ui.checkbox(&mut crop, "Cut black edges");
        if crop {
            let c = s.crop.get_or_insert([0; 4]);
            egui::Grid::new("crop").num_columns(4).show(ui, |ui| {
                for (i, (v, name)) in c
                    .iter_mut()
                    .zip(["Left", "Right", "Top", "Bottom"])
                    .enumerate()
                {
                    ui.label(name);
                    ui.add(egui::DragValue::new(v).range(0..=400).speed(2));
                    *v -= *v % 2;
                    if i == 1 {
                        ui.end_row();
                    }
                }
            });
        } else {
            s.crop = None;
        }
        if s.title != before {
            let plain = job::default_output(&s.input);
            s.output = match s.title.as_deref() {
                Some("all") => plain.with_extension(""),
                _ => plain,
            };
            self.look(&ui.ctx().clone());
        }
    }

    fn video_transform(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let mut measure = false;
        let s = &mut self.sc.s;
        row(ui, "Denoise", |ui| {
            let mut how = if s.five_frame {
                "ai".to_string()
            } else {
                s.denoise.clone()
            };
            combo(
                ui,
                "denoise",
                &mut how,
                &[
                    ("off", "Off"),
                    ("light", "Light"),
                    ("medium", "Medium"),
                    ("strong", "Strong"),
                    ("ai", "AI, five frames"),
                ],
            );
            s.five_frame = how == "ai";
            if !s.five_frame {
                s.denoise = how;
            }
        });
        if s.five_frame {
            model_pick(ui, "Denoise model", &mut s.five_frame_model, &self.library);
            let mut auto = s.sigma.is_none();
            ui.checkbox(&mut auto, "Measure the noise by itself");
            if auto {
                s.sigma = None;
            } else {
                let v = s
                    .sigma
                    .get_or_insert(self.sc.measured.map_or(15.0, |(_, u)| u));
                slide(
                    ui,
                    "Noise level",
                    v,
                    3.0..=60.0,
                    |v| format!("{v:.0}"),
                    "5 faint, 20 noisy, 40 very noisy. Too high removes detail.",
                );
            }
            ui.horizontal(|ui| {
                let can = s.input.is_file() && self.sc.measure_rx.is_none();
                measure = ui
                    .add_enabled(can, egui::Button::new("Measure now"))
                    .clicked();
                note(ui, self.sc.measure_note.as_str());
            });
        } else {
            note(
                ui,
                "Best for camcorder noise: AI, five frames. It is slower.",
            );
        }
        slide(
            ui,
            "Brighten",
            &mut s.brighten,
            0..=100,
            or_off,
            "Lifts shadows; black and white stay put. 20 to 40 suits dim tape.",
        );
        slide(
            ui,
            "Soften edge outlines",
            &mut s.dehalo,
            0..=100,
            or_off,
            "Reduces the bright rims a camera leaves. About 40 suits tape.",
        );
        let mut line_up = s.colour_align.is_some();
        ui.checkbox(&mut line_up, "Line up colour with the picture");
        if line_up {
            let (u, v) = s.colour_align.get_or_insert((0, 0));
            ui.horizontal(|ui| {
                ui.label("Lines too low: blue");
                ui.add(egui::DragValue::new(u).range(-8..=8));
                ui.label("red");
                ui.add(egui::DragValue::new(v).range(-8..=8));
            });
        } else {
            s.colour_align = None;
        }
        let mut tint = s.colour_shift.is_some();
        ui.checkbox(&mut tint, "Correct a colour cast");
        if tint {
            let (u, v) = s.colour_shift.get_or_insert((0, 0));
            slide(ui, "Less blue", u, -40..=40, |v| v.to_string(), "");
            slide(ui, "Less red", v, -40..=40, |v| v.to_string(), "");
        } else {
            s.colour_shift = None;
        }
        if measure {
            self.measure(&ctx);
        }
    }

    fn convert(&mut self, ui: &mut Ui) {
        note(ui, "AI model");
        let chosen = self.sc.s.model.clone();
        let mut models = steps::upscalers(&self.library, self.fp16, chosen.as_deref());
        // Not a file, and only for video.
        let extra = PathBuf::from(flashvsr::NAME);
        let installed = flashvsr::usual_folder().is_some_and(|f| flashvsr::is_installed(&f));
        if installed && !models.contains(&extra) {
            models.push(extra);
        }
        for m in models {
            let (name, what) = steps::model_name(&m);
            let r = card(ui, None, &name, what, chosen.as_ref() == Some(&m));
            if r.on_hover_text(m.display().to_string()).clicked() {
                self.sc.s.model = Some(m);
            }
        }
        if card(
            ui,
            None,
            "No AI",
            "A plain enlargement, very fast",
            chosen.is_none(),
        )
        .clicked()
        {
            self.sc.s.model = None;
        }
        ui.horizontal(|ui| {
            if ui.button("Other file…").clicked()
                && let Some(p) = pick_file("Choose an ONNX model", &["onnx"])
            {
                self.sc.s.model = Some(p);
            }
            self.download_button(ui);
        });
        if let Some(m) = &chosen {
            heading(ui, &format!("Options for {}", steps::model_name(m).0));
            let s = &mut self.sc.s;
            slide(
                ui,
                "Sharpen during AI",
                &mut s.ai_sharpen,
                0..=100,
                or_off,
                "Makes edges steeper, without bright outlines.",
            );
            slide(
                ui,
                "AI strength",
                &mut s.ai_strength,
                0..=100,
                |v| v.to_string(),
                "Lower mixes in a plain enlargement, closer to the original.",
            );
            if s.uses_flashvsr() {
                row(ui, "Colours", |ui| {
                    combo(
                        ui,
                        "flashvsr_colours",
                        &mut s.flashvsr_colours,
                        &[
                            ("source", "Of the video"),
                            ("model", "FlashVSR's own, paler"),
                        ],
                    );
                });
                note(
                    ui,
                    "FlashVSR draws detail that was never filmed. Faces can come out as someone else's. Try a preview first.",
                );
            }
        }
        if !installed {
            note(
                ui,
                "FlashVSR, which invents sharp detail, is an optional extra. The README says how to add it.",
            );
        }
        heading(ui, "Enlarge");
        let size = self.sc.still.as_ref().map(|t| {
            let [l, r, t_, b] = self.sc.s.crop.unwrap_or_default();
            (
                (t.resolution()[0] as u32).saturating_sub(l + r),
                (t.resolution()[1] as u32).saturating_sub(t_ + b),
            )
        });
        self.enlarge(ui, size, "about ");
    }

    fn enlarge(&mut self, ui: &mut Ui, size: Option<(u32, u32)>, about: &str) {
        choices(
            ui,
            &mut self.sc.s.scale,
            &[(1, "1 ×"), (2, "2 ×"), (3, "3 ×"), (4, "4 ×")],
        );
        if let Some((w, h)) = size {
            let n = self.sc.s.scale as u32;
            note(
                ui,
                format!("{w} × {h} becomes {about}{} × {}", w * n, h * n),
            );
        }
    }

    /// Offers the usual models while they are missing.
    fn download_button(&mut self, ui: &mut Ui) {
        let (a, b) = self.usual_models_known();
        if !(a && b)
            && ui
                .button("Download models")
                .on_hover_text(
                    "The AI upscalers and the five-frame denoiser (about 25 MB), checked against known checksums",
                )
                .clicked()
        {
            self.spawn(
                &ui.ctx().clone(),
                vec!["models".into(), "get".into(), "all".into()],
                Job::Models,
            );
        }
    }

    /// Whether an upscaler and the denoiser are in the models folder.
    fn usual_models_known(&self) -> (bool, bool) {
        let denoiser = |p: &&PathBuf| p.to_string_lossy().to_lowercase().contains("fastdvdnet");
        let n = self.library.iter().filter(denoiser).count();
        (self.library.len() > n, n > 0)
    }

    fn finish(&mut self, ui: &mut Ui) {
        let s = &mut self.sc.s;
        slide(
            ui,
            "Smooth over time",
            &mut s.smooth,
            0..=100,
            or_off,
            "Calms shimmer in fine detail. About 50 suits tape footage.",
        );
        slide(
            ui,
            "Sharpen",
            &mut s.sharpen,
            0..=100,
            or_off,
            "Crisps up the enlarged picture. Use this or sharpening during AI, not both.",
        );
        // Left alone, the amount follows the denoise settings.
        let mut auto = s.grain.is_none();
        let mut amount = s.effective_grain();
        let r = slide(
            ui,
            "Film grain",
            &mut amount,
            0..=30,
            or_off,
            "A little (3) stops cleaned video looking plastic.",
        );
        if r.changed() {
            s.grain = Some(amount);
            auto = false;
        }
        if ui
            .checkbox(&mut auto, "Choose the grain to match the denoising")
            .changed()
        {
            s.grain = (!auto).then_some(amount);
        }
    }

    fn save_as(&mut self, ui: &mut Ui) {
        ui.label("Save as");
        let mut text = self.sc.s.output.display().to_string();
        ui.horizontal(|ui| {
            let wide = ui.available_width() - 84.0;
            if ui
                .add(
                    egui::TextEdit::singleline(&mut text)
                        .desired_width(wide)
                        .margin(Margin::symmetric(8, 7)),
                )
                .changed()
            {
                self.sc.s.output = PathBuf::from(text);
            }
            if ui.button("Browse").clicked() {
                let out = &self.sc.s.output;
                let mut d = rfd::FileDialog::new().set_title("Save the result as");
                if let Some(dir) = out.parent().filter(|d| d.is_dir()) {
                    d = d.set_directory(dir);
                }
                if let Some(n) = out.file_name() {
                    d = d.set_file_name(n.to_string_lossy());
                }
                if let Some(p) = d.save_file() {
                    self.sc.s.output = p;
                }
            }
        });
    }

    fn video_save(&mut self, ui: &mut Ui) {
        self.save_as(ui);
        let s = &mut self.sc.s;
        ui.checkbox(&mut s.overwrite, "Replace the result if it exists");
        row(ui, "Format", |ui| {
            combo(
                ui,
                "codec",
                &mut s.codec,
                &[
                    ("h265", "H.265"),
                    ("h264", "H.264"),
                    ("av1", "AV1"),
                    ("prores", "ProRes"),
                ],
            );
        });
        note(
            ui,
            match s.codec.as_str() {
                "h264" => "Plays on the oldest devices. Bigger files.",
                "av1" => "The smallest files. Needs a recent player.",
                "prores" => "For editing. Very big files.",
                _ => "Small files, plays on most devices.",
            },
        );
        if s.codec != "prores" {
            row(ui, "Encode on", |ui| {
                combo(
                    ui,
                    "encoder",
                    &mut s.encoder,
                    &[
                        ("auto", "Fastest found"),
                        ("gpu", "Graphics card"),
                        ("cpu", "Processor"),
                    ],
                );
            });
            note(
                ui,
                "An NVIDIA graphics card is much faster. The processor makes somewhat smaller files.",
            );
            let mut auto = s.crf.is_none();
            ui.checkbox(&mut auto, "Usual quality for the format");
            if auto {
                s.crf = None;
            } else {
                slide(
                    ui,
                    "Quality number",
                    s.crf.get_or_insert(20),
                    10..=35,
                    |v| v.to_string(),
                    "Lower is better and bigger. 18 is very good.",
                );
            }
        }
        heading(ui, "Stopping and carrying on");
        let mut every = s.chunk_secs.unwrap_or(30);
        if slide(
            ui,
            "Keep finished work every",
            &mut every,
            10..=120,
            |v| format!("{v} s"),
            "Seconds of video. After a stop, work carries on from there.",
        )
        .changed()
        {
            s.chunk_secs = Some(every);
        }
        ui.checkbox(&mut self.sc.restart, "Start over, ignoring unfinished work");
    }

    /// Everything there is to set for a photo.
    fn picture_panel(&mut self, ui: &mut Ui) {
        ui.label(strong("AI model"));
        let chosen = self.sc.s.model.clone();
        let mut models = steps::upscalers(&self.library, self.fp16, chosen.as_deref());
        // Not a file, and offered before it is installed.
        let extra = PathBuf::from(seedvr2::NAME);
        if !models.contains(&extra) {
            models.push(extra);
        }
        model_list(ui, "photo_model", &mut self.sc.s.model, "No AI", &models);
        match &self.sc.s.model {
            Some(m) => note(ui, steps::model_name(m).1),
            None => note(ui, "A plain enlargement, very fast"),
        }
        if self.sc.s.uses_seedvr2() {
            self.about_seedvr2(ui);
        } else {
            self.download_button(ui);
        }

        heading(ui, "Size");
        let size = self.sc.photo.as_ref().map(|p| p.pixels.dimensions());
        self.enlarge(ui, size, "");

        ui.add_space(6.0);
        let s = &mut self.sc.s;
        if s.model.is_some() {
            slide(
                ui,
                "AI strength",
                &mut s.ai_strength,
                0..=100,
                |v| format!("{v}%"),
                "",
            )
            .on_hover_text("Lower stays closer to the original");
            slide(
                ui,
                "Sharpness",
                &mut s.ai_sharpen,
                0..=100,
                |v| {
                    if v == 0 {
                        "Off".into()
                    } else {
                        format!("{v}%")
                    }
                },
                "",
            );
        }
        let before = s.brighten;
        slide(
            ui,
            "Brightness",
            &mut s.brighten,
            0..=100,
            |v| {
                if v == 0 {
                    "Off".into()
                } else {
                    format!("+{v}")
                }
            },
            "",
        )
        .on_hover_text("Lifts the dark parts. The photo shows it as you move this.");
        if s.brighten != before {
            // The result was made without it: back to the photo.
            self.sc.compare = None;
            self.sc.result_rx = None;
        }

        heading(ui, "Save");
        self.picture_save(ui);

        ui.add_space(4.0);
        egui::CollapsingHeader::new("More options").show_unindented(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 10.0;
            if ui.button("Use another model file…").clicked()
                && let Some(p) = pick_file("Choose an ONNX model", &["onnx"])
            {
                self.sc.s.model = Some(p);
            }
            model_pick(
                ui,
                "Model for poor JPEGs",
                &mut self.sc.s.model_compressed,
                &self.library,
            );
            note(
                ui,
                "Used instead of the model above for JPEGs of quality below about 85.",
            );
            if self.seedvr2 {
                ui.menu_button("Remove SeedVR2…", |ui| {
                    if ui.button("Delete it and free its space").clicked() {
                        ui.close();
                        self.remove_seedvr2(&ui.ctx().clone());
                    }
                });
            }
            if let Some(f) = &self.sc.photo {
                note(ui, format!("This photo: {}", f.about));
            }
            if !self.sc.png {
                slide(
                    ui,
                    "JPEG XL distance",
                    &mut self.sc.s.jxl_distance,
                    0.1..=3.0,
                    |v| format!("{v:.1}"),
                    "1.0 looks the same as a perfect copy; lower is better and bigger.",
                );
            }
        });
    }

    fn remove_seedvr2(&mut self, ctx: &egui::Context) {
        if self.sc.s.uses_seedvr2() {
            self.sc.s.model = self.usual_models().0;
        }
        let args = ["models", "remove", seedvr2::NAME];
        self.spawn(ctx, args.map(String::from).to_vec(), Job::Models);
    }

    /// How well SeedVR2 suits this computer, and a button to install it.
    fn about_seedvr2(&mut self, ui: &mut Ui) {
        let p = palette(ui.ctx());
        let pixels = self.sc.photo.as_ref().map(|f| {
            let n = self.sc.s.scale as u64;
            f.pixels.width() as u64 * f.pixels.height() as u64 * n * n
        });
        let time = |size| options::roughly(self.computer.seconds(size));
        let time = match pixels {
            Some(n) => format!("{} for this photo", time(n)),
            None => format!("{} for a photo of 2 megapixels", time(2_000_000)),
        };
        let suits = self.computer.suits();
        let (text, ink) = match (&suits, &self.computer.card) {
            (seedvr2::Suits::Well, Some((card, _))) => {
                (format!("Suits this PC ({card}): {time}"), p.accent_text)
            }
            (seedvr2::Suits::Slowly | seedvr2::Suits::Well, _) => (
                format!("Slow on this PC, which has no large NVIDIA card: {time}"),
                p.text,
            ),
            (seedvr2::Suits::No, _) => (
                "Not for this computer: it needs an NVIDIA card with 8 GB, or 16 GB of memory"
                    .into(),
                p.bad,
            ),
        };
        ui.label(RichText::new(text).small().color(ink));
        if self.seedvr2 {
            return;
        }
        let size = self.computer.download();
        if primary(
            ui,
            suits != seedvr2::Suits::No,
            &format!("Install ({size} download)"),
        )
        .on_hover_text(
            "Fetches SeedVR2, its weights and its own Python, for your user only. It can be \
             removed under More options.",
        )
        .clicked()
        {
            self.spawn(
                &ui.ctx().clone(),
                ["models", "get", seedvr2::NAME, "--progress"]
                    .map(String::from)
                    .to_vec(),
                Job::Models,
            );
        }
    }

    fn picture_save(&mut self, ui: &mut Ui) {
        let mut renamed = choices(ui, &mut self.sc.png, &[(false, "JPEG XL"), (true, "PNG")]);
        note(
            ui,
            if self.sc.png {
                "Big files that open everywhere."
            } else {
                "Small files. Some programs cannot open them yet."
            },
        );
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.button("Folder…").clicked()
                    && let Some(d) = pick_folder("Save the results in")
                {
                    self.sc.folder = Some(d);
                    renamed = true;
                }
                if self.sc.folder.is_some()
                    && ui
                        .button("Reset")
                        .on_hover_text("Save next to the original")
                        .clicked()
                {
                    self.sc.folder = None;
                    renamed = true;
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let place = match &self.sc.folder {
                        Some(d) => d.display().to_string(),
                        None => "Next to the original".into(),
                    };
                    ui.add(egui::Label::new(&place).truncate())
                        .on_hover_text(&place);
                });
            });
        });
        let many = self.sc.pictures.len() > 1;
        let there = (self.sc.pictures.iter()).any(|p| p.planned.exists());
        if there {
            ui.label("If it was enhanced before");
            let all = [
                (Again::KeepBoth, "Keep both"),
                (Again::Replace, "Replace"),
                (Again::Skip, "Skip"),
            ];
            if !many && self.sc.again == Again::Skip {
                self.sc.again = Again::KeepBoth;
            }
            choices(ui, &mut self.sc.again, &all[..if many { 3 } else { 2 }]);
        }
        if renamed {
            self.name_results();
        }
    }

    /// Shown when there is nothing to look at yet.
    fn empty(&self, ui: &mut Ui, size: egui::Vec2, text: &str, busy: bool) {
        let p = palette(ui.ctx());
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        ui.painter().rect_filled(rect, 12, p.stage);
        let ink = theme::DARK.muted;
        if busy {
            let r = egui::Rect::from_center_size(rect.center(), vec2(32.0, 32.0));
            ui.put(r, egui::Spinner::new().size(28.0).color(ink));
        } else {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                text,
                egui::FontId::proportional(16.0),
                ink,
            );
        }
    }

    fn video_middle(&mut self, ui: &mut Ui, todo: &mut Todo) {
        let idle = self.run.is_none();
        if let Some(found) = &self.sc.offers {
            let tex = self.sc.offers_tex.as_ref();
            let mut close = false;
            ui.horizontal(|ui| {
                ui.heading("Three ways to restore this video");
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    close = ghost(ui, true, "Close").clicked();
                });
            });
            ScrollArea::vertical().show(ui, |ui| {
                todo.use_offer = offer_list(ui, found, tex, idle);
            });
            if close {
                self.sc.offers = None;
                self.sc.offers_tex = None;
            }
            return;
        }
        let size = vec2(
            ui.available_width(),
            (ui.available_height() - 48.0).max(120.0),
        );
        let sc = &mut self.sc;
        if let Some((a, b)) = &sc.compare {
            view::show(ui, &mut sc.view, size, a, Some(b), None);
        } else if let Some(t) = &sc.still {
            view::show(ui, &mut sc.view, size, t, None, None);
        } else {
            let text = if sc.s.input.as_os_str().is_empty() {
                "Open a video, or drop one here"
            } else if sc.s.input.is_dir() {
                "Everything in this folder will be enhanced"
            } else {
                "No picture to show"
            };
            let busy = sc.still_rx.is_some() || sc.titles_rx.is_some();
            self.empty(ui, size, text, busy);
        }
        let ctx = ui.ctx().clone();
        let mut fetch = None;
        ui.horizontal(|ui| {
            ui.set_min_height(38.0);
            let sc = &mut self.sc;
            if sc.compare.is_some()
                && let Some(c) = &sc.preview_clip
                && ghost(ui, true, "Play clip")
                    .on_hover_text("Opens the preview in your video player")
                    .clicked()
            {
                open_file(c);
            }
            let Some(f) = &sc.facts else { return };
            let end = (f.seconds - 0.1).max(0.1);
            ui.add_enabled_ui(idle, |ui| {
                ui.spacing_mut().slider_width = (ui.available_width() - 290.0).max(60.0);
                let r = ui
                    .add(egui::Slider::new(&mut sc.at, 0.0..=end).show_value(false))
                    .on_hover_text("Where the preview starts");
                if r.changed() {
                    sc.s.preview_at = Some(sc.at);
                }
                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                    fetch = Some(sc.at);
                }
            });
            ui.label(format!(
                "{} / {}",
                steps::clock(sc.at),
                steps::clock(f.seconds)
            ));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                view::zoom_buttons(ui, &mut sc.view);
            });
        });
        if let Some(at) = fetch {
            self.sc.compare = None;
            self.fetch_still(&ctx, at);
        }
    }

    fn picture_middle(&mut self, ui: &mut Ui, todo: &mut Todo) {
        let idle = self.run.is_none();
        let many = self.sc.pictures.len() > 1;
        let mut again = false;
        ui.horizontal(|ui| {
            ui.set_min_height(38.0);
            let sc = &mut self.sc;
            let p = palette(ui.ctx());
            let text = if sc.compare.is_some() {
                "Drag the line to compare"
            } else if sc.part().is_some() {
                "Click a part to try it first"
            } else {
                ""
            };
            ui.label(RichText::new(text).color(p.muted));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                view::zoom_buttons(ui, &mut sc.view);
                let done = (sc.pictures.get(sc.current))
                    .filter(|p| p.state == PictureState::Done)
                    .map(|p| p.output.clone());
                if sc.compare.is_some() {
                    if ghost(ui, true, "Back to the original").clicked() {
                        sc.compare = None;
                        sc.view = view::View::default();
                    }
                } else if done.is_some() && ghost(ui, true, "Show result").clicked() {
                    again = true;
                }
                if let Some(d) = done {
                    if ghost(ui, true, "Open")
                        .on_hover_text(d.display().to_string())
                        .clicked()
                    {
                        open_file(&d);
                    }
                    if ghost(ui, idle, "Enhance the result")
                        .on_hover_text(
                            "Opens the saved result as a new photo, to enhance it further",
                        )
                        .clicked()
                    {
                        todo.add_pictures = vec![d];
                    }
                }
            });
        });
        if again {
            self.show_result(&ui.ctx().clone());
        }
        let strip = if many { 88.0 } else { 0.0 };
        let size = vec2(
            ui.available_width(),
            (ui.available_height() - strip).max(120.0),
        );
        let part = self.sc.part();
        let sc = &mut self.sc;
        if let Some((a, b)) = &sc.compare {
            view::show(ui, &mut sc.view, size, a, Some(b), None);
        } else if let Some(f) = &sc.photo {
            let (w, h) = (f.pixels.width() as f32, f.pixels.height() as f32);
            let mark = part.map(|[x, y, pw, ph]| {
                let (x, y, pw, ph) = (x as f32, y as f32, pw as f32, ph as f32);
                egui::Rect::from_min_max(pos2(x / w, y / h), pos2((x + pw) / w, (y + ph) / h))
            });
            let clicked = view::show(ui, &mut sc.view, size, &f.tex, None, mark);
            if idle && let Some(at) = clicked {
                sc.part_at = at;
            }
        } else {
            let busy = sc.photo_rx.is_some();
            let text = if sc.pictures.is_empty() {
                "Add photos, or drop them here"
            } else {
                "This picture cannot be shown"
            };
            self.empty(ui, size, text, busy);
        }
        if many {
            self.strip(ui, todo);
        }
    }

    /// The row of small pictures. Only the ones in sight are loaded.
    fn strip(&mut self, ui: &mut Ui, todo: &mut Todo) {
        let p = palette(ui.ctx());
        let idle = self.run.is_none();
        let side = 72.0;
        let step = side + 8.0;
        let n = self.sc.pictures.len();
        ScrollArea::horizontal().show_viewport(ui, |ui, seen| {
            ui.set_width(n as f32 * step);
            ui.set_height(side + 4.0);
            let origin = ui.max_rect().min;
            let first = (seen.left() / step).max(0.0) as usize;
            let last = ((seen.right() / step) as usize + 1).min(n);
            for i in first..last {
                let one = &self.sc.pictures[i];
                let r = egui::Rect::from_min_size(
                    origin + vec2(i as f32 * step + 2.0, 2.0),
                    vec2(side, side),
                );
                let name = one.path.file_name().unwrap_or_default().to_string_lossy();
                let resp = ui.interact(r, ui.scope_id().with(("thumb", i)), egui::Sense::click());
                resp.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::Role::Button, idle, name.as_ref())
                });
                let paint = ui.painter();
                paint.rect_filled(r, 8, p.stage);
                if let Some(t) = self.thumbs.get(&one.path) {
                    egui::Image::new(t).corner_radius(8).paint_at(ui, r);
                }
                let paint = ui.painter();
                if i == self.sc.current || resp.has_focus() {
                    let s = Stroke::new(2.0, p.accent_text);
                    paint.rect_stroke(r, 8, s, egui::StrokeKind::Outside);
                }
                let mark = match &one.state {
                    _ if self.doing == Some(i) => Some(("…", p.accent)),
                    PictureState::Done => Some(("", p.accent)),
                    PictureState::Failed(_) => Some(("!", p.bad)),
                    PictureState::Waiting => None,
                };
                if let Some((m, fill)) = mark {
                    let c = r.right_bottom() - vec2(14.0, 14.0);
                    let ink = if fill == p.bad { p.ground } else { p.on_accent };
                    paint.circle_filled(c, 10.0, fill);
                    if m.is_empty() {
                        // A tick, drawn: not every font has one.
                        let at = [vec2(-4.5, 0.5), vec2(-1.5, 3.5), vec2(4.5, -3.5)];
                        paint.line(at.map(|v| c + v).to_vec(), Stroke::new(2.0, ink));
                    } else {
                        let font = egui::FontId::proportional(13.0);
                        paint.text(c, egui::Align2::CENTER_CENTER, m, font, ink);
                    }
                }
                let hover = match &one.state {
                    PictureState::Failed(why) => format!("{name}\n{why}"),
                    _ => name.into_owned(),
                };
                if resp.on_hover_text(hover).clicked() && idle {
                    todo.picture = Some(i);
                }
            }
        });
    }

    fn status(&self) -> String {
        let (d, t) = self.sc.progress;
        match &self.sc.phase {
            Phase::Running => match self.job {
                Job::Options if t > 0 => format!("Trying option {} of {t}", (d + 1).min(t)),
                Job::Models if t > 0 => {
                    format!(
                        "Downloading, {:.0}%{}",
                        d as f32 * 100.0 / t as f32,
                        self.left(d, t)
                    )
                }
                Job::Models => "Fetching or checking models…".into(),
                Job::Part => "Trying this part…".into(),
                _ if self.picture && t > 1 => {
                    format!("Picture {} of {t}{}", d + 1, self.left(d, t))
                }
                _ if self.picture => "Enhancing the picture…".into(),
                _ if t > 0 => format!(
                    "{:.0}%, {d} of {t} frames{}",
                    d as f32 * 100.0 / t as f32,
                    self.left(d, t)
                ),
                _ => "Starting…".into(),
            },
            Phase::Failed(m) => m.clone(),
            Phase::Stopped => "Stopped. What is finished is kept.".into(),
            Phase::Done if self.job == Job::Whole => match self.sc.pictures.get(self.sc.current) {
                Some(p) if self.sc.progress.1 == 1 && p.state == PictureState::Done => {
                    let name = p.output.file_name().unwrap_or_default();
                    format!("Saved as {}", name.to_string_lossy())
                }
                _ => "Finished and saved".into(),
            },
            Phase::Done if self.job == Job::Preview && self.sc.estimate.is_some() => {
                self.sc.estimate.clone().unwrap_or_default()
            }
            _ => String::new(),
        }
    }

    fn left(&self, done: u64, total: u64) -> String {
        match self.started {
            Some(s) if done > 0 => {
                let secs =
                    s.elapsed().as_secs_f64() * (total - done.min(total)) as f64 / done as f64;
                format!(", {} left", options::roughly(secs))
            }
            _ => String::new(),
        }
    }

    fn footer(&mut self, ui: &mut Ui) {
        let p = palette(ui.ctx());
        let ctx = ui.ctx().clone();
        let running = self.run.is_some();
        let (d, t) = self.sc.progress;
        if running {
            let part = if t > 0 { d as f32 / t as f32 } else { 0.0 };
            let (r, _) =
                ui.allocate_exact_size(vec2(ui.available_width(), 4.0), egui::Sense::hover());
            ui.painter().rect_filled(r, 2, p.line);
            let mut done = r;
            done.set_width(r.width() * part.clamp(0.0, 1.0));
            ui.painter().rect_filled(done, 2, p.accent);
        }
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let problem = self.sc.s.problem();
                if running {
                    if primary(ui, true, "Stop").clicked() {
                        self.stop();
                    }
                } else if self.picture {
                    let n = self.sc.pictures.len();
                    let ready = n > 0 && (self.seedvr2 || !self.sc.s.uses_seedvr2());
                    if n > 1 {
                        if primary(ui, ready, &format!("Enhance all {n}")).clicked() {
                            self.start_all(&ctx);
                        }
                        if ghost(ui, ready, "Only this one").clicked() {
                            self.start_one(&ctx, self.sc.current);
                        }
                    } else if primary(ui, ready, "Enhance").clicked() {
                        self.start_one(&ctx, 0);
                    }
                    if self.sc.part().is_some()
                        && ghost(ui, ready, "Try this part")
                            .on_hover_text(
                                "Enhances only the framed part, to see what the settings do",
                            )
                            .clicked()
                    {
                        self.start_part(&ctx);
                    }
                } else {
                    let label = match self.sc.phase {
                        Phase::Stopped if self.job == Job::Whole => "Continue",
                        _ => "Start",
                    };
                    if primary(ui, problem.is_none(), label).clicked() {
                        self.start_video(&ctx);
                    }
                    let mut s = self.sc.s.clone();
                    // A preview has its own name, so an existing result is no obstacle.
                    s.overwrite = true;
                    let one = s.title.as_deref() != Some("all")
                        && (s.input.is_file() || chitra_enhance::disc::source(&s.input).is_some());
                    let can = one && s.problem().is_none();
                    let secs = &mut self.sc.s.preview_secs;
                    ui.add_enabled(
                        can,
                        egui::DragValue::new(secs)
                            .range(1..=30)
                            .suffix(" s")
                            .speed(0.1),
                    )
                    .on_hover_text("Length of the preview");
                    if ghost(ui, can, "Preview").clicked() {
                        self.start_preview(&ctx);
                    }
                }
                if ghost(ui, true, "Details")
                    .on_hover_text("The command and what it says")
                    .clicked()
                {
                    self.show_details = !self.show_details;
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let status = self.status();
                    let failed = matches!(self.sc.phase, Phase::Failed(_));
                    let (text, ink) = if !status.is_empty() {
                        (status, if failed { p.bad } else { p.text })
                    } else if !self.sc.note.is_empty() {
                        (self.sc.note.clone(), p.muted)
                    } else {
                        let quiet = self.picture || self.sc.s.input.as_os_str().is_empty();
                        let why = problem.filter(|_| !quiet);
                        (why.unwrap_or_else(|| self.hardware()), p.muted)
                    };
                    ui.add(egui::Label::new(RichText::new(&text).color(ink)).truncate())
                        .on_hover_text(text);
                });
            });
        });
    }

    fn hardware(&self) -> String {
        match self.sc.s.device.as_str() {
            "auto" => "Runs on the fastest hardware found".into(),
            "cpu" => "Runs on the processor".into(),
            d => format!("Runs on {d}"),
        }
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_settings;
        let idle = self.run.is_none();
        egui::Window::new("Settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(380.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 10.0;
                ui.label(strong("Look"));
                let mut t = ctx.options(|o| o.theme_preference);
                if choices(
                    ui,
                    &mut t,
                    &[
                        (ThemePreference::Dark, "Dark"),
                        (ThemePreference::Light, "Light"),
                        (ThemePreference::System, "Same as the computer"),
                    ],
                ) {
                    theme::choose_theme(ctx, t);
                }
                heading(ui, "Hardware");
                ui.add_enabled_ui(idle, |ui| {
                    let s = &mut self.sc.s;
                    row(ui, "Run on", |ui| {
                        combo(
                            ui,
                            "device",
                            &mut s.device,
                            &[
                                ("auto", "Fastest found"),
                                ("tensorrt", "NVIDIA TensorRT"),
                                ("cuda", "NVIDIA CUDA"),
                                ("directml", "DirectML"),
                                ("coreml", "Core ML"),
                                ("cpu", "Processor"),
                            ],
                        );
                    });
                    slide(
                        ui,
                        "Graphics memory to use",
                        &mut s.vram_gb,
                        2..=24,
                        |v| format!("{v} GB"),
                        "",
                    );
                    // One computer: both screens use the same.
                    self.other.s.device = s.device.clone();
                    self.other.s.vram_gb = s.vram_gb;
                    let mut tile = s.tile.is_some();
                    ui.checkbox(&mut tile, "Set the tile size myself");
                    if tile {
                        let v = s.tile.get_or_insert(256);
                        slide(
                            ui,
                            "Largest tile",
                            v,
                            64..=1024,
                            |v| format!("{v} pixels"),
                            "Smaller needs less graphics memory and is slower.",
                        );
                    } else {
                        s.tile = None;
                    }
                    self.other.s.tile = s.tile;
                    ui.label("ONNX Runtime library");
                    ui.add(egui::TextEdit::singleline(&mut self.ort).desired_width(f32::INFINITY));
                });
                heading(ui, "Models");
                if ui
                    .add_enabled(idle, egui::Button::new("Add your own model…"))
                    .on_hover_text("An ONNX model: it is checked, then kept in your models folder")
                    .clicked()
                    && let Some(p) = pick_file("Choose an ONNX model", &["onnx"])
                {
                    self.spawn(
                        ctx,
                        vec!["models".into(), "add".into(), p.display().to_string()],
                        Job::Models,
                    );
                }
                ui.separator();
                if ui.button("About and licence").clicked() {
                    self.show_about = true;
                }
            });
        self.show_settings = open;
    }

    fn details_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_details;
        egui::Window::new("Details")
            .open(&mut open)
            .default_size([680.0, 420.0])
            .show(ctx, |ui| {
                ui.label(strong("The same from the command line"));
                let cmd = job::command_line(&self.sc.s.args());
                ui.add(egui::Label::new(RichText::new(&cmd).monospace()).wrap());
                if ui.button("Copy").clicked() {
                    ctx.copy_text(cmd);
                }
                ui.separator();
                ScrollArea::both()
                    .stick_to_bottom(true)
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        if self.log.is_empty() {
                            note(ui, "Nothing has run yet.");
                        }
                        for l in &self.log {
                            ui.label(RichText::new(l).monospace());
                        }
                    });
            });
        self.show_details = open;
    }
}

/// The three options with their pictures; returns the one to use, if pressed.
fn offer_list(
    ui: &mut Ui,
    found: &options::Report,
    together: Option<&TextureHandle>,
    enabled: bool,
) -> Option<usize> {
    let p = palette(ui.ctx());
    let mut chosen = None;
    for (n, o) in found.offers.iter().enumerate() {
        Frame::new()
            .fill(p.panel)
            .stroke(Stroke::new(1.0, p.edge))
            .corner_radius(10)
            .inner_margin(14)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(strong(format!("{}. {}", n + 1, o.choice.title)));
                    if o.choice.recommended {
                        ui.label(RichText::new("suggested for this video").color(p.accent_text));
                    }
                });
                ui.label(&o.choice.what);
                match (&o.speed, &o.error) {
                    (Some((whole, fps)), _) => {
                        note(
                            ui,
                            format!(
                                "Whole video: {} ({fps:.1} frames per second)",
                                options::roughly(*whole)
                            ),
                        );
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(enabled, egui::Button::new("Use these settings"))
                                .clicked()
                            {
                                chosen = Some(n);
                            }
                            if ui.button("Play sample").clicked() {
                                open_file(&o.clip);
                            }
                            if ui.button("Before and after").clicked() {
                                open_file(&o.picture);
                            }
                        });
                    }
                    (None, e) => {
                        ui.colored_label(
                            p.bad,
                            format!(
                                "Could not be tried: {}",
                                e.as_deref().unwrap_or("unknown reason")
                            ),
                        );
                    }
                }
            });
    }
    if let Some(tex) = together {
        note(
            ui,
            "One frame: original (top left), 1 (top right), 2 and 3 (below)",
        );
        let width = ui.available_width();
        let ratio = tex.resolution()[1] as f32 / tex.resolution()[0] as f32;
        ui.image((tex.id(), vec2(width, width * ratio)));
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How far right anything reaches in a panel of 300 points.
    fn reach(draw: impl Fn(&mut Ui)) -> f32 {
        let ctx = egui::Context::default();
        theme::setup(&ctx);
        let mut right = 0.0;
        // The second frame is laid out with what the first one learnt.
        for _ in 0..2 {
            let mut out = ctx.run_ui(Default::default(), |ui| {
                let left = ui.max_rect().left();
                ui.scope(|ui| {
                    ui.set_max_width(300.0);
                    draw(ui);
                    right = ui.min_rect().right() - left;
                });
            });
            out.textures_delta.clear();
        }
        right
    }

    #[test]
    fn long_names_stay_inside_the_panel() {
        let long = PathBuf::from(format!("/models/{}.onnx", "a_very_long_name_".repeat(12)));
        let all = [long.clone(), "short.onnx".into()];
        let right = reach(|ui| model_list(ui, "a", &mut Some(long.clone()), "None", &all));
        assert!(right <= 301.0, "the list reaches {right}");
        let right = reach(|ui| model_pick(ui, "Model", &mut Some(long.clone()), &all));
        assert!(right <= 301.0, "the list and its button reach {right}");
        let text = "long ".repeat(60);
        let right = reach(|ui| {
            row(ui, "Name", |ui| {
                combo(ui, "c", &mut text.clone(), &[("a", "A")]);
            });
        });
        assert!(right <= 301.0, "the row reaches {right}");
        let right = reach(|ui| _ = card(ui, None, &text, "what it is", true));
        assert!(right <= 301.0, "the card reaches {right}");
    }
}
