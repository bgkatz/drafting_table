package com.bk.drawing

import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.sin

// Drafting guides: a ruler (straight edge), a square (two straight edges
// at a right angle) and a compass, all physical stand-ins that constrain the raster stroke tools (brush / eraser /
// shade) without changing anything about how a stroke is drawn.
//
// Everything here is doc-px and pure Kotlin. The constraint is applied
// to each sample in DrawingSurfaceView.handleStrokeEvent *before* the
// samples are packed into a BatchSamples, so native never knows a guide
// was involved: pressure, prediction, bake and undo are untouched, and
// the cost is a few flops per sample.
//
// Guides are per document (<docDir>/guides.txt), like a ruler left on
// the desk while you turn pages. They are drawn by GuideOverlayView, a
// plain View stacked over the SurfaceView, so they never reach the page
// pixels, thumbnails or exports. A finger on a guide holds it (see
// DrawingSurfaceView.routeFingerGuide), so one hand can slide the ruler
// while the pen draws.

/** Ruler model. p0→p1 is the *working edge* (edge A, the one with tick
 *  marks, the one position snapping lines up with targets). The body
 *  extends `width` doc-px to the left of p0→p1 (normal n = (-u.y, u.x)
 *  with y down), and its far side is edge B, also usable. */
class RulerGuide {
    var visible = false
    var x0 = 0f; var y0 = 0f
    var x1 = 0f; var y1 = 0f
    var width = kDefaultWidthDoc

    val length: Float get() = hypot(x1 - x0, y1 - y0)

    /** Along-edge coordinate t and normal coordinate s of (px, py), plus
     *  the unit axes, into out = [t, s, ux, uy, nx, ny]. False when the
     *  ruler is degenerate. */
    fun local(px: Float, py: Float, out: FloatArray): Boolean {
        val len = length
        if (len < 1e-3f) return false
        val ux = (x1 - x0) / len
        val uy = (y1 - y0) / len
        val nx = -uy
        val ny = ux
        val dx = px - x0
        val dy = py - y0
        out[0] = dx * ux + dy * uy
        out[1] = dx * nx + dy * ny
        out[2] = ux; out[3] = uy; out[4] = nx; out[5] = ny
        return true
    }

    /** Doc-px distance from (px, py) to the ruler's body rectangle
     *  (0 inside). Used to pick a guide when both are showing. */
    fun distanceTo(px: Float, py: Float, tmp: FloatArray): Float {
        if (!local(px, py, tmp)) return Float.MAX_VALUE
        val t = tmp[0]; val s = tmp[1]
        val dt = when { t < 0f -> -t; t > length -> t - length; else -> 0f }
        val ds = when { s < 0f -> -s; s > width -> s - width; else -> 0f }
        return hypot(dt, ds)
    }

    /** Displayed angle of the working edge in degrees, [0, 360),
     *  0° = right, 90° = up (doc y grows down). */
    fun displayAngleDeg(): Float {
        val a = Math.toDegrees(atan2(-(y1 - y0), x1 - x0).toDouble()).toFloat()
        return ((a % 360f) + 360f) % 360f
    }

    companion object {
        const val kDefaultWidthDoc = 64f
    }
}

/** Compass model: centre and radius. The radius handle sits on the
 *  circle at `handleAngle` (radians, doc convention) so it stays where
 *  the user last dragged it. */
class CompassGuide {
    var visible = false
    var cx = 0f; var cy = 0f
    var radius = 0f
    var handleAngle = 0f

    val handleX: Float get() = cx + radius * cos(handleAngle)
    val handleY: Float get() = cy + radius * sin(handleAngle)

    fun distanceTo(px: Float, py: Float): Float =
        abs(hypot(px - cx, py - cy) - radius)
}

/** Square (right-angle ruler, like the head of a drafting machine): two
 *  arms meeting at a corner. (cx, cy) is the INSIDE corner — the one
 *  that gets used, so it is the anchor that snaps and that the square
 *  turns about. The inner edge of arm 1 runs from it along `angle` for
 *  `len1`; the inner edge of arm 2 runs along the perpendicular
 *  (n = (-u.y, u.x), y down) for `len2`. The bodies are `width` wide and
 *  lie outside the angle, so the outer edges meet at the outer corner
 *  (-width, -width) in the (u, n) frame. The mirror-image square is the
 *  same thing with the arm lengths swapped and a quarter turn, so there
 *  is no separate flip. */
class SquareGuide {
    var visible = false
    var cx = 0f; var cy = 0f
    var angle = 0f
    var len1 = 0f; var len2 = 0f
    var width = RulerGuide.kDefaultWidthDoc

    val ux: Float get() = cos(angle)
    val uy: Float get() = sin(angle)
    val nx: Float get() = -sin(angle)
    val ny: Float get() = cos(angle)
    /** Far ends of the two inner edges. */
    val end1X: Float get() = cx + ux * len1
    val end1Y: Float get() = cy + uy * len1
    val end2X: Float get() = cx + nx * len2
    val end2Y: Float get() = cy + ny * len2
    val outerX: Float get() = cx - (ux + nx) * width
    val outerY: Float get() = cy - (uy + ny) * width
    val valid: Boolean get() = len1 >= 1f && len2 >= 1f

    /** (t, s) of a doc point along arm 1 / arm 2 from the inside corner. */
    fun localT(px: Float, py: Float): Float = (px - cx) * ux + (py - cy) * uy
    fun localS(px: Float, py: Float): Float = (px - cx) * nx + (py - cy) * ny

    /** Is local (t, s) on either arm's body, grown by `slop`? */
    fun containsLocal(t: Float, s: Float, slop: Float = 0f): Boolean =
        (t >= -width - slop && t <= len1 + slop && s >= -width - slop && s <= slop) ||
        (t >= -width - slop && t <= slop && s >= -width - slop && s <= len2 + slop)

    /** Doc-px distance to the L-shaped body (0 inside). */
    fun distanceTo(px: Float, py: Float): Float {
        val t = localT(px, py); val s = localS(px, py)
        fun rectDist(t0: Float, t1: Float, s0: Float, s1: Float): Float {
            val dt = when { t < t0 -> t0 - t; t > t1 -> t - t1; else -> 0f }
            val ds = when { s < s0 -> s0 - s; s > s1 -> s - s1; else -> 0f }
            return hypot(dt, ds)
        }
        return minOf(rectDist(-width, len1, -width, 0f), rectDist(-width, 0f, -width, len2))
    }

    /** Arm 1's direction as a display angle: degrees in [0, 360),
     *  0 = right, 90 = up. */
    fun displayAngleDeg(): Float {
        val a = Math.toDegrees(-angle.toDouble()).toFloat()
        return ((a % 360f) + 360f) % 360f
    }
}

class Guides {
    val ruler = RulerGuide()
    val compass = CompassGuide()
    val square = SquareGuide()

    val anyVisible: Boolean get() = ruler.visible || compass.visible || square.visible

    // ---- Stroke constraint ---------------------------------------------
    //
    // Chosen once per stroke at pen-down, then applied to every sample
    // (real and predicted) of that stroke. The per-stroke snapshot of the
    // geometry means a guide edit can't move a stroke mid-flight.
    //
    // The ruler and the square are solid bodies the pen can't enter, from
    // any side: one rectangle for the ruler, two (one per arm) for the
    // square. It's solved as a sliding contact: each sample moves the pen
    // from where it last was towards the raw point; if that path enters a
    // rectangle, the pen stops on the face it hit and slides along it
    // (the raw point projected onto that face). Pulling away, or rounding
    // an outside corner, is free; in the square's inside corner the slide
    // along one arm stops against the other. That makes an edge a
    // straight line to draw along, and an end a wall rather than a
    // teleport onto the nearer long edge.
    //
    // Doubles throughout: the pen is kept in doc coordinates (two
    // rectangles share it), and float32 at page-sized coordinates would
    // leave a pen "on" a face a rounding error inside it.

    private enum class Mode { NONE, SOLID, COMPASS }
    private var mode = Mode.NONE
    // Snapshot of the solid body: per rectangle an origin, a unit axis u
    // (length `len`), a unit axis n (extent `wid`); the body is
    // 0 <= t <= len, 0 <= s <= wid in that frame.
    private var nRects = 0
    private val rOx = DoubleArray(2); private val rOy = DoubleArray(2)
    private val rUx = DoubleArray(2); private val rUy = DoubleArray(2)
    private val rNx = DoubleArray(2); private val rNy = DoubleArray(2)
    private val rLen = DoubleArray(2); private val rWid = DoubleArray(2)
    // Compass snapshot.
    private var sx0 = 0f; private var sy0 = 0f
    private var sR = 0f
    // Contact state, advanced by real samples only. Predicted samples
    // run from a copy so the revert-and-replace of the predicted tail
    // can't leave the solver somewhere the pen never really went.
    // Solid: pen position (doc). Compass: last direction, for a sample
    // that lands exactly on the centre.
    private var penX = 0.0; private var penY = 0.0
    private var lastDirX = 1f; private var lastDirY = 0f
    private val tmp = FloatArray(6)
    private val lbP = DoubleArray(4)
    private val lbQ = DoubleArray(4)
    // Results of the helpers below (no allocation per sample).
    private var hitRect = -1; private var hitFace = -1; private var hitU = 0.0
    private var outX = 0.0; private var outY = 0.0

    val strokeConstrained: Boolean get() = mode != Mode.NONE

    private fun setRect(i: Int, ox: Float, oy: Float, ux: Float, uy: Float,
                        nx: Float, ny: Float, len: Float, wid: Float) {
        rOx[i] = ox.toDouble(); rOy[i] = oy.toDouble()
        rUx[i] = ux.toDouble(); rUy[i] = uy.toDouble()
        rNx[i] = nx.toDouble(); rNy[i] = ny.toDouble()
        rLen[i] = len.toDouble(); rWid[i] = wid.toDouble()
    }

    /** Pen-down at doc (x, y): pick the guide. A pen-down far from all
     *  of them still gets constrained (a ruler on the desk blocks a
     *  stroke no matter where it started); when several guides are
     *  showing, the nearest one wins. */
    fun beginStroke(x: Float, y: Float) {
        mode = Mode.NONE
        val r = ruler
        val c = compass
        val q = square
        val dRuler = if (r.visible && r.length >= 1f) r.distanceTo(x, y, tmp)
                     else Float.MAX_VALUE
        val dSquare = if (q.visible && q.valid) q.distanceTo(x, y) else Float.MAX_VALUE
        val dCompass = if (c.visible && c.radius >= 1f) c.distanceTo(x, y)
                       else Float.MAX_VALUE
        val best = minOf(dRuler, minOf(dSquare, dCompass))
        if (best == Float.MAX_VALUE) return
        if (best == dRuler) {
            if (!r.local(x, y, tmp)) return
            setRect(0, r.x0, r.y0, tmp[2], tmp[3], tmp[4], tmp[5], r.length, r.width)
            nRects = 1
            beginSolid(x, y)
        } else if (best == dSquare) {
            // Both arms start at the outer corner. Arm 1 runs along u
            // with its body towards +n (up to the inner edge); arm 2 runs
            // along n with its body towards +u.
            setRect(0, q.outerX, q.outerY, q.ux, q.uy, q.nx, q.ny,
                    q.len1 + q.width, q.width)
            setRect(1, q.outerX, q.outerY, q.nx, q.ny, q.ux, q.uy,
                    q.len2 + q.width, q.width)
            nRects = 2
            beginSolid(x, y)
        } else {
            sx0 = c.cx; sy0 = c.cy; sR = c.radius
            mode = Mode.COMPASS
            val dx = x - sx0; val dy = y - sy0
            val d = hypot(dx, dy)
            if (d > 1e-4f) { lastDirX = dx / d; lastDirY = dy / d }
            else { lastDirX = cos(c.handleAngle); lastDirY = sin(c.handleAngle) }
        }
    }

    private fun beginSolid(x: Float, y: Float) {
        mode = Mode.SOLID
        penX = x.toDouble(); penY = y.toDouble()
        // Pen-down on the body: start on the nearest face of the body's
        // outline (a face point that isn't inside the other arm).
        var bestD = Double.MAX_VALUE
        var bx = penX; var by = penY
        var inside = false
        for (i in 0 until nRects) {
            if (!insideRect(i, penX, penY)) continue
            inside = true
            for (face in 0 until 4) {
                faceProject(i, face, penX, penY)
                val cx = outX; val cy = outY
                var blocked = false
                for (j in 0 until nRects) {
                    if (j != i && insideRect(j, cx, cy)) blocked = true
                }
                if (blocked) continue
                val d = (cx - penX) * (cx - penX) + (cy - penY) * (cy - penY)
                if (d < bestD) { bestD = d; bx = cx; by = cy }
            }
        }
        if (inside) { penX = bx; penY = by }
    }

    fun endStroke() { mode = Mode.NONE }

    /** Constrain the first `count` [x, y, p] triples of `xyp` in place.
     *  The first `realCount` advance the contact state; the rest
     *  (prediction) are solved from a copy of it. */
    fun constrain(xyp: FloatArray, realCount: Int, count: Int = realCount) {
        if (mode == Mode.NONE) return
        val keepX = penX; val keepY = penY
        val keepDx = lastDirX; val keepDy = lastDirY
        var savedX = penX; var savedY = penY
        var savedDx = lastDirX; var savedDy = lastDirY
        for (i in 0 until count) {
            if (i == realCount) {
                // Real samples done: remember where they left the solver.
                savedX = penX; savedY = penY; savedDx = lastDirX; savedDy = lastDirY
            }
            val k = i * 3
            if (mode == Mode.COMPASS) {
                val dx = xyp[k] - sx0
                val dy = xyp[k + 1] - sy0
                val d = hypot(dx, dy)
                if (d > 1e-4f) { lastDirX = dx / d; lastDirY = dy / d }
                xyp[k]     = sx0 + lastDirX * sR
                xyp[k + 1] = sy0 + lastDirY * sR
            } else {
                stepSolid(xyp[k].toDouble(), xyp[k + 1].toDouble())
                xyp[k]     = penX.toFloat()
                xyp[k + 1] = penY.toFloat()
            }
        }
        if (count > realCount) {
            penX = savedX; penY = savedY; lastDirX = savedDx; lastDirY = savedDy
        } else if (realCount == 0) {
            penX = keepX; penY = keepY; lastDirX = keepDx; lastDirY = keepDy
        }
    }

    private fun localT(i: Int, x: Double, y: Double): Double =
        (x - rOx[i]) * rUx[i] + (y - rOy[i]) * rUy[i]
    private fun localS(i: Int, x: Double, y: Double): Double =
        (x - rOx[i]) * rNx[i] + (y - rOy[i]) * rNy[i]

    private fun insideLocal(i: Int, t: Double, s: Double): Boolean =
        t > kEps && t < rLen[i] - kEps && s > kEps && s < rWid[i] - kEps

    private fun insideRect(i: Int, x: Double, y: Double): Boolean =
        insideLocal(i, localT(i, x, y), localS(i, x, y))

    /** Doc point (x, y) projected onto `face` of rectangle i, clamped to
     *  the face's extent, into outX / outY. */
    private fun faceProject(i: Int, face: Int, x: Double, y: Double) {
        var t = localT(i, x, y)
        var s = localS(i, x, y)
        when (face) {
            kFaceT0 -> { t = 0.0;     s = s.coerceIn(0.0, rWid[i]) }
            kFaceT1 -> { t = rLen[i]; s = s.coerceIn(0.0, rWid[i]) }
            kFaceS0 -> { t = t.coerceIn(0.0, rLen[i]); s = 0.0 }
            else    -> { t = t.coerceIn(0.0, rLen[i]); s = rWid[i] }
        }
        outX = rOx[i] + t * rUx[i] + s * rNx[i]
        outY = rOy[i] + t * rUy[i] + s * rNy[i]
    }

    /** The first rectangle the segment p -> q enters, into hitRect /
     *  hitFace. False if the way is clear. */
    private fun firstBlock(px: Double, py: Double, qx: Double, qy: Double): Boolean {
        var best = -1; var bestFace = -1; var bestU = Double.MAX_VALUE
        for (i in 0 until nRects) {
            val face = blockingFace(i, px, py, qx, qy)
            if (face >= 0 && hitU < bestU) { best = i; bestFace = face; bestU = hitU }
        }
        hitRect = best; hitFace = bestFace
        return best >= 0
    }

    /** Move the pen from (penX, penY) towards raw (qx, qy). */
    private fun stepSolid(qx: Double, qy: Double) {
        if (!firstBlock(penX, penY, qx, qy)) { penX = qx; penY = qy; return }
        // Slide: the raw point projected onto the face it hit.
        val i = hitRect
        faceProject(i, hitFace, qx, qy)
        var cx = outX; var cy = outY
        // The square's inside corner: the slide along this arm runs into
        // the other one. Stop on that arm's face instead.
        for (j in 0 until nRects) {
            if (j == i) continue
            val f = blockingFace(j, penX, penY, cx, cy)
            if (f >= 0) { faceProject(j, f, cx, cy); cx = outX; cy = outY }
        }
        // Past the face's end (rounding an outside corner): if the rest
        // of the way is clear, the pen gets there.
        if (!firstBlock(cx, cy, qx, qy)) { penX = qx; penY = qy }
        else { penX = cx; penY = cy }
    }

    /** Liang-Barsky clip of the doc segment p -> q against rectangle i.
     *  Returns the face it enters through when the segment passes
     *  through the interior (not merely along a face or through a
     *  corner), else -1; hitU is the entry parameter. */
    private fun blockingFace(i: Int, px: Double, py: Double,
                             qx: Double, qy: Double): Int {
        val pt = localT(i, px, py); val ps = localS(i, px, py)
        val qt = localT(i, qx, qy); val qs = localS(i, qx, qy)
        val len = rLen[i]; val wid = rWid[i]
        val dt = qt - pt
        val ds = qs - ps
        var u0 = 0.0
        var u1 = 1.0
        var face = -1
        // Each constraint is p * u <= q. Reused scratch: this runs per pen
        // sample, so no allocation here.
        val ps4 = lbP; val qs4 = lbQ
        ps4[0] = -dt; ps4[1] = dt; ps4[2] = -ds; ps4[3] = ds
        qs4[0] = pt; qs4[1] = len - pt; qs4[2] = ps; qs4[3] = wid - ps
        for (k in 0 until 4) {
            val p = ps4[k]
            val q = qs4[k]
            if (p == 0.0) {
                if (q < 0.0) return -1          // parallel and outside
                continue
            }
            val r = q / p
            if (p < 0.0) {
                if (r >= u0) { u0 = r; face = k }
            } else if (r < u1) {
                u1 = r
            }
            if (u0 > u1) return -1
        }
        if (u1 - u0 <= 1e-9) return -1
        // Grazing along a face or clipping a corner never enters the
        // interior; test the middle of the clipped span.
        val um = (u0 + u1) * 0.5
        if (!insideLocal(i, pt + dt * um, ps + ds * um)) return -1
        if (face < 0) {
            // Started inside (can't normally happen): nearest face.
            val dA = ps; val dB = wid - ps; val d0 = pt; val d1 = len - pt
            face = when (minOf(minOf(dA, dB), minOf(d0, d1))) {
                d0 -> kFaceT0; d1 -> kFaceT1; dA -> kFaceS0; else -> kFaceS1
            }
        }
        hitU = u0
        return face
    }

    private companion object {
        // Face ids match the Liang-Barsky constraint order:
        // t >= 0, t <= len, s >= 0, s <= width.
        const val kFaceT0 = 0
        const val kFaceT1 = 1
        const val kFaceS0 = 2
        const val kFaceS1 = 3
        const val kEps = 1e-6
    }

    // ---- Persistence -----------------------------------------------------

    fun serialize(): String {
        val r = ruler; val c = compass
        return "ruler=${if (r.visible) 1 else 0}\n" +
               "ruler_x0=${r.x0}\nruler_y0=${r.y0}\n" +
               "ruler_x1=${r.x1}\nruler_y1=${r.y1}\n" +
               "ruler_width=${r.width}\n" +
               "compass=${if (c.visible) 1 else 0}\n" +
               "compass_cx=${c.cx}\ncompass_cy=${c.cy}\n" +
               "compass_r=${c.radius}\ncompass_handle=${c.handleAngle}\n" +
               "square=${if (square.visible) 1 else 0}\n" +
               "square_cx=${square.cx}\nsquare_cy=${square.cy}\n" +
               "square_angle=${square.angle}\n" +
               "square_len1=${square.len1}\nsquare_len2=${square.len2}\n" +
               "square_width=${square.width}\n" +
               "square_ref=inner\n"
    }

    /** Reset to "nothing placed", then apply whatever keys `text` has. */
    fun load(text: String?) {
        ruler.visible = false; ruler.x0 = 0f; ruler.y0 = 0f; ruler.x1 = 0f; ruler.y1 = 0f
        ruler.width = RulerGuide.kDefaultWidthDoc
        compass.visible = false; compass.cx = 0f; compass.cy = 0f
        compass.radius = 0f; compass.handleAngle = 0f
        square.visible = false; square.cx = 0f; square.cy = 0f; square.angle = 0f
        square.len1 = 0f; square.len2 = 0f
        square.width = RulerGuide.kDefaultWidthDoc
        if (text == null) return
        var squareRefInner = false
        for (line in text.lines()) {
            val eq = line.indexOf('=')
            if (eq <= 0) continue
            val key = line.substring(0, eq).trim()
            val raw = line.substring(eq + 1).trim()
            val f = raw.toFloatOrNull()?.takeIf { it.isFinite() }
            when (key) {
                "ruler"          -> ruler.visible = raw == "1"
                "ruler_x0"       -> f?.let { ruler.x0 = it }
                "ruler_y0"       -> f?.let { ruler.y0 = it }
                "ruler_x1"       -> f?.let { ruler.x1 = it }
                "ruler_y1"       -> f?.let { ruler.y1 = it }
                "ruler_width"    -> f?.let { if (it > 1f) ruler.width = it }
                "compass"        -> compass.visible = raw == "1"
                "compass_cx"     -> f?.let { compass.cx = it }
                "compass_cy"     -> f?.let { compass.cy = it }
                "compass_r"      -> f?.let { compass.radius = maxOf(0f, it) }
                "compass_handle" -> f?.let { compass.handleAngle = it }
                "square"         -> square.visible = raw == "1"
                "square_cx"      -> f?.let { square.cx = it }
                "square_cy"      -> f?.let { square.cy = it }
                "square_angle"   -> f?.let { square.angle = it }
                "square_len1"    -> f?.let { square.len1 = maxOf(0f, it) }
                "square_len2"    -> f?.let { square.len2 = maxOf(0f, it) }
                "square_width"   -> f?.let { if (it > 1f) square.width = it }
                "square_ref"     -> squareRefInner = raw == "inner"
            }
        }
        // A degenerate saved guide is as good as none.
        if (ruler.length < 1f) ruler.visible = false
        if (compass.radius < 1f) compass.visible = false
        if (!squareRefInner && square.len1 > 0f) {
            // Saved by the first build of the square, where (cx, cy) was
            // the outer corner and the lengths were the outer edges.
            // Same body, re-expressed from the inside corner.
            val w = square.width
            square.cx += (square.ux + square.nx) * w
            square.cy += (square.uy + square.ny) * w
            square.len1 -= w; square.len2 -= w
        }
        if (!square.valid) square.visible = false
    }
}

/**
 * Draws the ruler and compass over the canvas. Touches fall straight
 * through (not clickable), like BrushPreviewView. Geometry is doc-px,
 * mapped to view-px through [docToView] on every draw, so a pan / zoom
 * only needs an invalidate().
 */
class GuideOverlayView(
    context: Context,
    private val guides: Guides,
    private val docToView: (Float, Float, FloatArray) -> Unit,
    private val viewScale: () -> Float,
    /** Ruler grip centre (doc-px) into the array; false = no grip now. */
    private val rulerGrip: (FloatArray) -> Boolean = { false },
    /** Square grip centre (doc-px) into the array; false = no grip now. */
    private val squareGrip: (FloatArray) -> Boolean = { false },
    /** Square rotate knob centre (doc-px) into the array; false = none. */
    private val squareKnob: (FloatArray) -> Boolean = { false },
) : View(context) {

    /** Draw the editing handles (ruler ends, compass centre / radius
     *  knob). True while the matching guide tool is active. */
    var showRulerHandles = false
        set(v) { if (field != v) { field = v; invalidate() } }
    var showSquareHandles = false
        set(v) { if (field != v) { field = v; invalidate() } }
    var showCompassHandles = false
        set(v) { if (field != v) { field = v; invalidate() } }

    private val density = context.resources.displayMetrics.density
    private val p = FloatArray(2)
    private val q = FloatArray(2)
    private val path = Path()

    private val bodyFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0x2E3A4F6B           // accent ink-blue, translucent
    }
    private val edgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0xD03A4F6B.toInt()
    }
    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0xB03A4F6B.toInt()
    }
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0xC03A4F6B.toInt()
    }
    private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0x80FFFFFF.toInt()
    }
    private val handleFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = 0xFFF5F0E6.toInt()   // paper
    }
    private val handleRing = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = 0xFFB5482E.toInt()   // hot
    }

    init {
        setWillNotDraw(false)
        isClickable = false
        isFocusable = false
    }

    override fun onDraw(canvas: Canvas) {
        if (guides.ruler.visible) drawRuler(canvas)
        if (guides.square.visible) drawSquare(canvas)
        if (guides.compass.visible) drawCompass(canvas)
    }

    private fun drawRuler(canvas: Canvas) {
        val r = guides.ruler
        val len = r.length
        if (len < 1f) return
        val ux = (r.x1 - r.x0) / len
        val uy = (r.y1 - r.y0) / len
        val nx = -uy
        val ny = ux
        val w = r.width

        // Body.
        path.reset()
        docToView(r.x0, r.y0, p); path.moveTo(p[0], p[1])
        docToView(r.x1, r.y1, p); path.lineTo(p[0], p[1])
        docToView(r.x1 + nx * w, r.y1 + ny * w, p); path.lineTo(p[0], p[1])
        docToView(r.x0 + nx * w, r.y0 + ny * w, p); path.lineTo(p[0], p[1])
        path.close()
        canvas.drawPath(path, bodyFill)

        // Edges: all four the same thin line, inset into the body by half
        // its width so none of it lies over the drawing side. A stroke
        // run along any edge is centred on it, so a line centred on the
        // edge (or a halo) would cover half the stroke. The ticks are
        // what mark edge A as the working edge.
        edgePaint.strokeWidth = 0.8f * density
        val inset = edgePaint.strokeWidth * 0.5f / viewScale().coerceAtLeast(1e-3f)
        // Edge A (inward = +n), edge B (inward = -n).
        drawInsetEdge(canvas, r.x0, r.y0, r.x1, r.y1, nx * inset, ny * inset)
        drawInsetEdge(canvas, r.x0 + nx * w, r.y0 + ny * w,
                      r.x1 + nx * w, r.y1 + ny * w, -nx * inset, -ny * inset)
        // Ends (inward = +u at p0, -u at p1).
        drawInsetEdge(canvas, r.x0, r.y0, r.x0 + nx * w, r.y0 + ny * w,
                      ux * inset, uy * inset)
        drawInsetEdge(canvas, r.x1, r.y1, r.x1 + nx * w, r.y1 + ny * w,
                      -ux * inset, -uy * inset)

        // Ticks along edge A, measured from p0, into the body.
        drawTicks(canvas, r.x0, r.y0, ux, uy, nx, ny, len, w)

        if (showRulerHandles) {
            drawHandle(canvas, r.x0, r.y0)
            drawHandle(canvas, r.x1, r.y1)
        }
        drawRulerGrip(canvas, nx, ny)
    }

    /** Doc segment a→b shifted by doc offset (ox, oy) into the body. */
    private fun drawInsetEdge(canvas: Canvas, ax: Float, ay: Float,
                              bx: Float, by: Float, ox: Float, oy: Float) {
        docToView(ax + ox, ay + oy, p)
        docToView(bx + ox, by + oy, q)
        canvas.drawLine(p[0], p[1], q[0], q[1], edgePaint)
    }

    private val gripDoc = FloatArray(2)

    /** The ruler's pen grip: a paper disc with a double arrow across the
     *  ruler (the direction it slides in hatch steps). */
    private fun drawRulerGrip(canvas: Canvas, nx: Float, ny: Float) {
        if (!rulerGrip(gripDoc)) return
        drawGripDisc(canvas, gripDoc[0], gripDoc[1])
        drawGripArrow(canvas, gripDoc[0], gripDoc[1], nx, ny)
    }

    private fun drawGripDisc(canvas: Canvas, gx: Float, gy: Float) {
        docToView(gx, gy, p)
        val rad = kGripDrawDp * density
        canvas.drawCircle(p[0], p[1], rad, handleFill)
        edgePaint.strokeWidth = 1.4f * density
        canvas.drawCircle(p[0], p[1], rad, edgePaint)
    }

    /** Double-headed arrow through a grip at doc (gx, gy), along the doc
     *  direction (dx, dy). */
    private fun drawGripArrow(canvas: Canvas, gx: Float, gy: Float,
                              dx: Float, dy: Float) {
        docToView(gx, gy, p)
        val cx = p[0]; val cy = p[1]
        docToView(gx + dx, gy + dy, q)
        var vx = q[0] - cx; var vy = q[1] - cy
        val vl = kotlin.math.sqrt(vx * vx + vy * vy)
        if (vl < 1e-6f) return
        vx /= vl; vy /= vl
        val rad = kGripDrawDp * density
        edgePaint.strokeWidth = 1.4f * density
        val arm = rad * 0.6f
        val head = rad * 0.28f
        val ax = vx * arm; val ay = vy * arm
        canvas.drawLine(cx - ax, cy - ay, cx + ax, cy + ay, edgePaint)
        val px = -vy * head; val py = vx * head
        for (sgn in gripSigns) {
            val tx = cx + ax * sgn; val ty = cy + ay * sgn
            val bx = tx - vx * head * sgn; val by = ty - vy * head * sgn
            canvas.drawLine(tx, ty, bx + px, by + py, edgePaint)
            canvas.drawLine(tx, ty, bx - px, by - py, edgePaint)
        }
    }
    private val gripSigns = floatArrayOf(1f, -1f)

    /** Ticks along a working edge from doc (ox, oy) in direction u for
     *  `len`, drawn into the body along n. Pitch coarsens as you zoom
     *  out so they never smear into a band. `reach` scales the tick
     *  lengths (the square has ticks on both sides of each arm, so its
     *  are shorter). */
    private fun drawTicks(canvas: Canvas, ox: Float, oy: Float,
                          ux: Float, uy: Float, nx: Float, ny: Float,
                          len: Float, w: Float, reach: Float = 1f) {
        val scale = viewScale()
        var pitch = 10f
        while (pitch * scale < 6f * density && pitch < 1e6f) pitch *= 5f
        val major = pitch * 10f
        val mid = pitch * 5f
        tickPaint.strokeWidth = 0.8f * density
        val n = floor(len / pitch).toInt()
        for (i in 0..n) {
            val t = i * pitch
            val tl = reach * when {
                isMultiple(t, major) -> w * 0.45f
                isMultiple(t, mid)   -> w * 0.30f
                else                 -> w * 0.16f
            }
            docToView(ox + ux * t, oy + uy * t, p)
            docToView(ox + ux * t + nx * tl, oy + uy * t + ny * tl, q)
            canvas.drawLine(p[0], p[1], q[0], q[1], tickPaint)
        }
    }

    /** The square: an L-shaped body with scales on all four long edges —
     *  the inner ones measured from the inside corner, the outer ones
     *  from the outer corner. Same look as the ruler. */
    private fun drawSquare(canvas: Canvas) {
        val g = guides.square
        if (!g.valid) return
        val ux = g.ux; val uy = g.uy; val nx = g.nx; val ny = g.ny
        val w = g.width
        val l1 = g.len1; val l2 = g.len2
        // Outline in local (t, s) from the inside corner: outer corner,
        // along arm 1's outer edge, its end, back along the inner edge to
        // the inside corner, down arm 2's inner edge, its end.
        sqT[0] = -w; sqS[0] = -w
        sqT[1] = l1; sqS[1] = -w
        sqT[2] = l1; sqS[2] = 0f
        sqT[3] = 0f; sqS[3] = 0f
        sqT[4] = 0f; sqS[4] = l2
        sqT[5] = -w; sqS[5] = l2
        path.reset()
        for (i in 0 until 6) {
            docToView(g.cx + ux * sqT[i] + nx * sqS[i],
                      g.cy + uy * sqT[i] + ny * sqS[i], p)
            if (i == 0) path.moveTo(p[0], p[1]) else path.lineTo(p[0], p[1])
        }
        path.close()
        canvas.drawPath(path, bodyFill)

        // Edges, inset into the body like the ruler's so none of the
        // outline lies over the drawing side.
        edgePaint.strokeWidth = 0.8f * density
        val inset = edgePaint.strokeWidth * 0.5f / viewScale().coerceAtLeast(1e-3f)
        for (i in 0 until 6) {
            val j = (i + 1) % 6
            // Inward normal of edge i -> j for this winding (t right, s
            // down in local terms): rotate the edge direction a quarter
            // turn towards the interior.
            val et = sqT[j] - sqT[i]; val es = sqS[j] - sqS[i]
            val el = kotlin.math.sqrt(et * et + es * es)
            if (el < 1e-3f) continue
            val it = -es / el * inset; val isd = et / el * inset
            val ox = ux * it + nx * isd; val oy = uy * it + ny * isd
            drawInsetEdge(canvas,
                g.cx + ux * sqT[i] + nx * sqS[i], g.cy + uy * sqT[i] + ny * sqS[i],
                g.cx + ux * sqT[j] + nx * sqS[j], g.cy + uy * sqT[j] + ny * sqS[j],
                ox, oy)
        }

        // Scales. Inner edges from the inside corner, ticks pointing out
        // into the body; outer edges from the outer corner, ticks
        // pointing in. Shortened so the two rows on an arm don't meet.
        val reach = 0.6f
        drawTicks(canvas, g.cx, g.cy, ux, uy, -nx, -ny, l1, w, reach)
        drawTicks(canvas, g.cx, g.cy, nx, ny, -ux, -uy, l2, w, reach)
        val ox0 = g.outerX; val oy0 = g.outerY
        drawTicks(canvas, ox0, oy0, ux, uy, nx, ny, l1 + w, w, reach)
        drawTicks(canvas, ox0, oy0, nx, ny, ux, uy, l2 + w, w, reach)

        if (showSquareHandles) {
            drawHandle(canvas, g.cx, g.cy)
            drawHandle(canvas, g.end1X, g.end1Y)
            drawHandle(canvas, g.end2X, g.end2Y)
            if (squareKnob(gripDoc)) drawRotateKnob(canvas, gripDoc[0], gripDoc[1], g)
        }
        if (squareGrip(gripDoc)) {
            drawGripDisc(canvas, gripDoc[0], gripDoc[1])
            drawGripArrow(canvas, gripDoc[0], gripDoc[1], ux, uy)
            drawGripArrow(canvas, gripDoc[0], gripDoc[1], nx, ny)
        }
    }

    /** The rotate knob: a stalk from the outer corner to a ringed disc
     *  with a curved arrow, so it reads as "turn" and not as one more
     *  drag-to-resize handle. */
    private fun drawRotateKnob(canvas: Canvas, kx: Float, ky: Float, g: SquareGuide) {
        docToView(g.outerX, g.outerY, p)
        docToView(kx, ky, q)
        handleRing.strokeWidth = 1.2f * density
        canvas.drawLine(p[0], p[1], q[0], q[1], handleRing)
        val rad = kKnobDrawDp * density
        canvas.drawCircle(q[0], q[1], rad, handleFill)
        handleRing.strokeWidth = 1.6f * density
        canvas.drawCircle(q[0], q[1], rad, handleRing)
        // Three-quarter arc with an arrowhead, drawn as short chords.
        val ar = rad * 0.52f
        val cx = q[0]; val cy = q[1]
        handleRing.strokeWidth = 1.3f * density
        var px = cx + ar; var py = cy
        val steps = 14
        for (i in 1..steps) {
            val a = (i.toFloat() / steps) * 4.6f
            val x = cx + ar * cos(a); val y = cy + ar * sin(a)
            canvas.drawLine(px, py, x, y, handleRing)
            px = x; py = y
        }
        val a = 4.6f
        val tx = -sin(a); val ty = cos(a)          // direction of travel
        val hl = rad * 0.34f
        canvas.drawLine(px, py, px - (tx + ty * 0.8f) * hl, py - (ty - tx * 0.8f) * hl, handleRing)
        canvas.drawLine(px, py, px - (tx - ty * 0.8f) * hl, py - (ty + tx * 0.8f) * hl, handleRing)
    }
    private val sqT = FloatArray(6)
    private val sqS = FloatArray(6)

    private fun isMultiple(t: Float, m: Float): Boolean {
        val k = t / m
        return abs(k - Math.round(k)) < 1e-3f
    }

    private val dash = DashPathEffect(floatArrayOf(6f, 5f), 0f)

    private fun drawCompass(canvas: Canvas) {
        val c = guides.compass
        if (c.radius < 1f) return
        val scale = viewScale()
        docToView(c.cx, c.cy, p)
        val rv = c.radius * scale
        haloPaint.strokeWidth = 3.0f * density
        ringPaint.strokeWidth = 1.2f * density
        canvas.drawCircle(p[0], p[1], rv, haloPaint)
        canvas.drawCircle(p[0], p[1], rv, ringPaint)

        // Centre pivot crosshair.
        val arm = 7f * density
        ringPaint.strokeWidth = 1.0f * density
        canvas.drawLine(p[0] - arm, p[1], p[0] + arm, p[1], ringPaint)
        canvas.drawLine(p[0], p[1] - arm, p[0], p[1] + arm, ringPaint)

        if (showCompassHandles) {
            // Radius arm, dashed, centre to knob.
            docToView(c.handleX, c.handleY, q)
            ringPaint.pathEffect = dash
            canvas.drawLine(p[0], p[1], q[0], q[1], ringPaint)
            ringPaint.pathEffect = null
            drawHandle(canvas, c.cx, c.cy)
            drawHandle(canvas, c.handleX, c.handleY)
        }
    }

    private fun drawHandle(canvas: Canvas, dx: Float, dy: Float) {
        docToView(dx, dy, q)
        val rad = kHandleDrawViewDp * density
        canvas.drawCircle(q[0], q[1], rad, handleFill)
        handleRing.strokeWidth = 1.6f * density
        canvas.drawCircle(q[0], q[1], rad, handleRing)
    }

    companion object {
        const val kHandleDrawViewDp = 7f
        /** Ruler grip: drawn radius and pen grab radius (dp). */
        const val kGripDrawDp = 13f
        const val kGripHitDp = 24f
        /** Square rotate knob: drawn radius, and how far outside the
         *  outer corner its centre sits (dp). */
        const val kKnobDrawDp = 10f
        const val kKnobOffsetDp = 26f
    }
}
