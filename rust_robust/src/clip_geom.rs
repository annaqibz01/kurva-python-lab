//! Sutherland-Hodgman axis-aligned edge clipping for Shoelace rasterization.

#[derive(Clone, Copy)]
pub struct ClippedEdge {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub orig_edge: usize,
    pub s0: f64,
    pub s1: f64,
}

pub fn clip_axis(
    poly: &[ClippedEdge],
    bound: f64,
    keep_greater: bool,
    is_x: bool,
) -> Vec<ClippedEdge> {
    if poly.is_empty() {
        return Vec::new();
    }
    let coord = |x: f64, y: f64| if is_x { x } else { y };
    let inside = |x: f64, y: f64| {
        let v = coord(x, y);
        if keep_greater {
            v >= bound
        } else {
            v <= bound
        }
    };

    let mut out: Vec<ClippedEdge> = Vec::with_capacity(poly.len() + 2);
    let mut entry_pt: Option<(f64, f64)> = None;
    let mut last_exit: Option<(f64, f64)> = None;

    for &e in poly {
        let in0 = inside(e.x0, e.y0);
        let in1 = inside(e.x1, e.y1);
        if in0 && in1 {
            if entry_pt.is_none() {
                entry_pt = Some((e.x0, e.y0));
            }
            out.push(e);
            last_exit = Some((e.x1, e.y1));
        } else if in0 && !in1 {
            let v0 = coord(e.x0, e.y0);
            let v1 = coord(e.x1, e.y1);
            let t = if (v1 - v0).abs() > 1e-15 {
                ((bound - v0) / (v1 - v0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ix = e.x0 + t * (e.x1 - e.x0);
            let iy = e.y0 + t * (e.y1 - e.y0);
            if entry_pt.is_none() {
                entry_pt = Some((e.x0, e.y0));
            }
            out.push(ClippedEdge {
                x0: e.x0,
                y0: e.y0,
                x1: ix,
                y1: iy,
                orig_edge: e.orig_edge,
                s0: e.s0,
                s1: e.s0 + t * (e.s1 - e.s0),
            });
            last_exit = Some((ix, iy));
        } else if !in0 && in1 {
            let v0 = coord(e.x0, e.y0);
            let v1 = coord(e.x1, e.y1);
            let t = if (v1 - v0).abs() > 1e-15 {
                ((bound - v0) / (v1 - v0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ix = e.x0 + t * (e.x1 - e.x0);
            let iy = e.y0 + t * (e.y1 - e.y0);
            if let Some(ex) = last_exit {
                if (ex.0 - ix).abs() > 1e-12 || (ex.1 - iy).abs() > 1e-12 {
                    out.push(ClippedEdge {
                        x0: ex.0,
                        y0: ex.1,
                        x1: ix,
                        y1: iy,
                        orig_edge: usize::MAX,
                        s0: 0.0,
                        s1: 0.0,
                    });
                }
            } else if entry_pt.is_none() {
                entry_pt = Some((ix, iy));
            }
            out.push(ClippedEdge {
                x0: ix,
                y0: iy,
                x1: e.x1,
                y1: e.y1,
                orig_edge: e.orig_edge,
                s0: e.s0 + t * (e.s1 - e.s0),
                s1: e.s1,
            });
            last_exit = Some((e.x1, e.y1));
        }
    }

    if let (Some(ent), Some(ex)) = (entry_pt, last_exit) {
        if (ex.0 - ent.0).abs() > 1e-12 || (ex.1 - ent.1).abs() > 1e-12 {
            out.push(ClippedEdge {
                x0: ex.0,
                y0: ex.1,
                x1: ent.0,
                y1: ent.1,
                orig_edge: usize::MAX,
                s0: 0.0,
                s1: 0.0,
            });
        }
    }
    out
}
