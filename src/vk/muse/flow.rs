//! Optional fusions for the stage256n and stage256f short-prompt paths.
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Flow {
    pub boost: Option<boost::Mode>,
    pub joined: bool,
    pub batch: bool,
    pub wide: bool,
    pub stream: bool,
    pub early: bool,
    pub lds: bool,
    pub dual: bool,
    pub mlp: Option<(&'static str, &'static str)>,
    pub tiles: tiles::Plans,
    pub down_skip: Option<&'static str>,
    pub skip: Option<&'static str>,
    pub inline_o: bool,
    pub pair: bool,
    pub gqa: Option<(&'static str, u32)>,
}
impl Flow {
    pub(super) fn out_kernel(self) -> &'static str {
        if self.dual {
            "dual_out"
        } else if self.lds {
            "lds_out"
        } else if self.early {
            "early_out"
        } else {
            "stream_out"
        }
    }
}
impl Device<'_> {
    pub(super) fn select_prefill(&mut self, name: &str) -> Result<()> {
        if let Some(mode) = boost::Mode::parse(name) {
            return mode.prepare(self);
        }

        if let Some(suffix) =
            name.strip_prefix("stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate+")
        {
            self.select_prefill("stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+gate")?;
            extra::select(self, suffix)?;
            if suffix == "att" {
                if let Some(key) = std::env::var_os("MUSE_DOWN_NORM") {
                    finish::select(self, &key.to_string_lossy())?;
                }
                if let Some(key) = std::env::var_os("MUSE_SIDE_NT") {
                    finish::select_side(self, &key.to_string_lossy())?;
                }
            }
            return Ok(());
        }
        if let Some(suffix) =
            name.strip_prefix("stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut+")
        {
            self.select_prefill("stage256n+quadpair+batch+wide+dual+shared+rows13x12+cut")?;
            return body::select(self, suffix);
        }
        if let Some(suffix) =
            name.strip_prefix("stage256n+quadpair+batch+wide+dual+shared+rows13x12+")
        {
            self.select_prefill("stage256n+quadpair+batch+wide+dual+shared+rows13x12")?;
            self.flow.tiles = tiles::plans(self, suffix)?;
            return Ok(());
        }
        if let Some(order) = name.strip_prefix("stage256n+quadpair+batch+wide+dual+shared+rows") {
            let (pair, down) = match order {
                "22" => (
                    ("rows_pair22", "seq1_2_2_0_0"),
                    ("rows_down22", "seq1_2_2_0_0"),
                ),
                "23" => (
                    ("rows_pair23", "seq1_2_3_0_0"),
                    ("rows_down23", "seq1_2_3_0_0"),
                ),
                "12" => (
                    ("rows_pair12", "seq1_1_2_0_0"),
                    ("rows_down12", "seq1_1_2_0_0"),
                ),
                "13x12" => (
                    ("rows_pair13", "seq1_1_3_0_0"),
                    ("rows_down12", "seq1_1_2_0_0"),
                ),
                "23x12" => (
                    ("rows_pair23", "seq1_2_3_0_0"),
                    ("rows_down12", "seq1_1_2_0_0"),
                ),
                _ => {
                    return Err(HerbertError::Config(format!(
                        "unsupported MLP schedule {order}"
                    )))
                }
            };
            self.select_prefill("stage256n+quadpair+batch+wide+dual+shared")?;
            issue::compile(self, pair.0, pair.1, true)?;
            issue::compile(self, down.0, down.1, false)?;
            self.flow.mlp = Some((pair.0, down.0));
            return Ok(());
        }
        if let Some(extra) = name.strip_prefix("stage256n+quadpair+batch+wide+dual") {
            if self.storage == Storage::Bf16 || (self.kv_f32 && !extra.is_empty()) {
                return Err(HerbertError::Config(
                    "+dual requires FP16 weights and its attention variants require FP16 KV".into(),
                ));
            }
            let attention = match extra {
                "" => None,
                "+reverse" => Some(("dual_reverse", "normal")),
                "+paired" => Some(("dual_paired", "pair")),
                "+shared" => Some(("dual_shared", "shared")),
                _ => {
                    return Err(HerbertError::Config(format!(
                        "unsupported dual mode {name}"
                    )))
                }
            };
            for (key, op, plan) in [
                ("dual_pair", "pair", "2short_sw"),
                ("dual_wide", "wide", "2short_sw"),
                ("dual_out", "out", "2short_sw"),
            ] {
                if !self.kernels.contains_key(key) {
                    tune::compile(self, key, plan, op)?;
                }
            }
            let inline_o = matches!(extra, "+paired" | "+shared");
            if let Some((key, cast)) = attention {
                let mut flags = vec!["GROUP=4", "UNROLL=2"];
                if inline_o {
                    flags.push("PACKED");
                }
                self.generated(key, 5, &flags, || side::fused("desc", cast))?;
            }
            self.select_prefill("stage256n+quadpair+batch+wide+lds")?;
            self.flow.dual = true;
            self.flow.inline_o = inline_o;
            if let Some((key, _)) = attention {
                self.flow.gqa = Some((key, 4));
            }
            return Ok(());
        }
        let early = name.ends_with("+early");
        let lds = name.ends_with("+lds");
        let stream = name.ends_with("+stream") || early || lds;
        let name = name
            .strip_suffix("+stream")
            .or_else(|| name.strip_suffix("+early"))
            .or_else(|| name.strip_suffix("+lds"))
            .unwrap_or(name);
        let wide = name.ends_with("+wide");
        if stream && !wide {
            return Err(HerbertError::Config(
                "+stream, +early and +lds require +wide".into(),
            ));
        }
        let name = name.strip_suffix("+wide").unwrap_or(name);
        if wide && !self.joint {
            return Err(HerbertError::Config(
                "+wide requires MUSE_LAYOUT=joint64".into(),
            ));
        }
        let (mode, option) = name.split_once('+').unwrap_or((name, ""));
        let batch = option.ends_with("+batch");
        let option = option.strip_suffix("+batch").unwrap_or(option);
        let (group, unroll, pair) = match option {
            "post" => (0, 0, false),
            "flow" => (1, 4, false),
            "duo" => (2, 4, false),
            "quad" => (4, 2, false),
            "pair" => (1, 4, true),
            "duopair" => (2, 4, true),
            "quadpair" => (4, 2, true),
            "tile" => (1, 8, false),
            "tilepair" => (1, 8, true),
            "tile2" => (2, 8, false),
            "tile2pair" => (2, 8, true),
            _ => {
                if wide || (self.joint && name != "base") {
                    return Err(HerbertError::Config(
                        "joint64 requires base or a fused pair mode".into(),
                    ));
                }
                self.select_tile(name)?;
                self.flow = Flow::default();
                return Ok(());
            }
        };
        if self.joint && !pair {
            return Err(HerbertError::Config(
                "joint64 requires base or a fused pair mode".into(),
            ));
        }
        if !matches!(mode, "stage256n" | "stage256f") {
            return Err(HerbertError::Config(format!(
                "unsupported Muse fusion {name}"
            )));
        }
        if pair && !(self.blocked && self.gpu.coopmat_f16acc) {
            return Err(HerbertError::Config(
                "paired SwiGLU requires block64 BF16 weights and cooperative FP16 stores".into(),
            ));
        }
        self.select_tile(mode)?;
        self.compile("residual", include_str!("residual.comp"), 5, &[])?;
        let gqa = if group == 0 || self.kv_f32 {
            None
        } else {
            self.compile("kv_only", include_str!("heads.comp"), 5, &["KV_ONLY"])?;
            let packed = mode == "stage256f";
            let tiled = option.starts_with("tile");
            let kernel = match (group, packed, tiled) {
                (1, false, false) => "gqa1",
                (1, true, false) => "gqa1p",
                (2, false, false) => "gqa2",
                (2, true, false) => "gqa2p",
                (4, false, false) => "gqa4",
                (4, true, false) => "gqa4p",
                (1, false, true) => "tile1",
                (1, true, true) => "tile1p",
                (2, false, true) => "tile2",
                (2, true, true) => "tile2p",
                _ => unreachable!(),
            };
            let (g, u) = (format!("GROUP={group}"), format!("UNROLL={unroll}"));
            let mut defs = vec![g.as_str(), u.as_str()];
            if tiled {
                defs.push("TILED");
            }
            if packed {
                defs.push("PACKED");
            }
            self.compile(kernel, include_str!("gqa.comp"), 5, &defs)?;
            Some((kernel, group))
        };
        if pair {
            let mut flags = vec![
                "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "PAIR",
            ];
            if self.joint {
                flags.push("JOIN");
            }
            self.compile("gate_up", include_str!("staged.comp"), 4, &flags)?;
        }
        if wide {
            self.compile(
                "qkvg_joint",
                include_str!("staged.comp"),
                4,
                &[
                    "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "WIDE",
                ],
            )?;
        }
        if stream {
            // +stream consumes each B fragment immediately. +early also
            // requests the next activation slice before the shared barrier.
            // +lds generates a separate unrolled order with the same stores.
            let mut flags = vec![
                "RM=4", "RN=4", "SM=4", "SN=2", "BK=64", "PAD=8", "BLOCK_W", "HOIST", "STREAM_B",
            ];
            if !early {
                flags.push("XA_LATE");
            }
            for (key, extra) in [
                (
                    if lds {
                        "lds_pair"
                    } else if early {
                        "early_pair"
                    } else {
                        "stream_pair"
                    },
                    &["PAIR", "JOIN"][..],
                ),
                (
                    if lds {
                        "lds_wide"
                    } else if early {
                        "early_wide"
                    } else {
                        "stream_wide"
                    },
                    &["WIDE"][..],
                ),
                (
                    if lds {
                        "lds_out"
                    } else if early {
                        "early_out"
                    } else {
                        "stream_out"
                    },
                    &[][..],
                ),
            ] {
                let mut defs = flags.clone();
                defs.extend_from_slice(extra);
                let source = include_str!("staged.comp");
                if lds {
                    if !self.kernels.contains_key(key) {
                        // Preload B one column (four products) ahead. Across
                        // z boundaries the next fragment has a separate value.
                        self.generated(key, 4, &defs, || {
                            lds::shader(source, "b4", key == "lds_pair")
                        })?;
                    }
                } else {
                    self.compile(key, source, 4, &defs)?;
                }
            }
            self.compile(
                "stream_skip",
                include_str!("residual.comp"),
                5,
                &["PRELOAD"],
            )?;
        }
        self.flow = Flow {
            boost: None,
            joined: true,
            wide,
            stream,
            early,
            lds,
            dual: false,
            mlp: None,
            tiles: tiles::Plans::default(),
            skip: None,
            down_skip: None,
            inline_o: false,
            batch,
            pair,
            gqa,
        };
        Ok(())
    }

    pub(super) fn residual(
        &self,
        cb: vk::CommandBuffer,
        rows: u32,
        projected: Buffer,
        post: Buffer,
        pre: Buffer,
        state: Buffer,
        packed: Buffer,
    ) {
        self.run(
            cb,
            if let Some(name) = self.flow.skip {
                name
            } else if self.flow.stream {
                "stream_skip"
            } else {
                "residual"
            },
            &[
                projected.into(),
                post.into(),
                pre.into(),
                state.into(),
                packed.into(),
            ],
            (rows, 1),
            &[],
        );
    }

    pub(super) fn gate_up(
        &self,
        cb: vk::CommandBuffer,
        rows: u32,
        input: Buffer,
        gate: Range,
        up: Range,
        output: Buffer,
    ) {
        self.run(
            cb,
            if let Some((pair, _)) = self.flow.mlp {
                pair
            } else if self.flow.dual {
                "dual_pair"
            } else if self.flow.lds {
                "lds_pair"
            } else if self.flow.early {
                "early_pair"
            } else if self.flow.stream {
                "stream_pair"
            } else {
                "gate_up"
            },
            &[input.into(), gate, up, output.into()],
            (1, FF / 64),
            &[rows, FF, H],
        );
    }
}
