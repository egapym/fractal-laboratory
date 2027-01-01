# Fractal Laboratory

A browser-based Mandelbrot and custom fractal formula explorer focused on deep zoom rendering, interactive experimentation, and algorithm research.

[Open Fractal Laboratory](https://fractal-laboratory.com/)

This project extends the original work by Bert Baron with advanced rendering modes, custom iteration formulas, Buddhabrot support, and optional WebGPU acceleration.

## Highlights

- Deep zoom support with automatic algorithm switching (Float64, perturbation, extended-float perturbation)
- Custom fractal formulas such as `z^2 + c`, `sin(z) + c`, and other parser-supported expressions
- Optional WebGPU renderers for standard Mandelbrot and custom formulas
- Experimental Buddhabrot rendering (CPU workers and WebGPU path)
- Parallel CPU rendering with tile-based Web Workers
- High-precision reference-point math using BigInt fixed-point arithmetic
- Interactive controls for palettes, supersampling, orbit visualization, coordinates, and image export

## Requirements

- A modern browser with support for:
	- ES modules
	- BigInt
	- Web Workers
- WebGPU is optional (used only when enabled and available)
- Node.js is recommended for running a local development server

## Quick Start

For the hosted explorer, see the [User Guide](https://fractal-laboratory.com/user-guide)
and [rendered examples](https://fractal-laboratory.com/examples).
The [Japanese explorer](https://fractal-laboratory.com/ja/) includes its own guide and gallery.

1. Clone this repository.
2. Start the local server:

```bash
node server.js
```

3. Open:

```text
http://localhost:3030
```

## Deploying to Cloudflare Pages

Use the existing Git-integrated Pages project with these build settings.

| Setting | Value |
| --- | --- |
| Production branch | `main` |
| Framework preset | None |
| Root directory | Repository root (leave blank) |
| Build command | `bash .github/pages-build/build.sh` |
| Build output directory | `dist` |
| Environment variable | `NODE_VERSION=24` |

Run the same build command locally with Node.js 24 from the repository root.
It installs the locked build tools, recreates `dist/` with the tracked public assets,
and generates the localized pages and sitemap. It bundles the explorer and each
Worker, keeps runtime translations and Buddhabrot WebGPU code available on demand,
and minifies HTML, CSS, and JavaScript.
Each build assigns new opaque names to JavaScript and CSS, including Worker
entry points and dynamically loaded chunks. The build omits source maps and
preserves the license notices in the vendored Bootstrap assets.

The Pages build randomizes local identifiers, shortens internal properties, removes
unused exports and packs WGSL fragments once per module. When changing dynamic
imports, check `dynamicKeys` and `unusedExports` in
`.github/pages-build/protect-modules.cjs`. Keep persisted keys and browser APIs
out of the property list. These measures slow static inspection. Browsers still
receive executable code and reconstruct the full shaders. Keep secrets off the
client and provide corresponding source for distributed GPL builds.

The `functions/` directory at the repository root applies the CSP to HTML responses
with a fresh nonce for Cloudflare JavaScript Detections. The build generates
`dist/_routes.json` so scripts, images, and other assets use static delivery.
Use `npx wrangler pages dev dist` from the repository root to check the response
headers locally. For Direct Upload projects, deploy with Wrangler from the same
directory so it includes the Pages Function.

The guide and examples use extensionless canonical URLs, and the sitemap lists
those same URLs. Cloudflare Pages redirects older `.html` links to the
corresponding pages. After deployment, verify the sitemap URLs return 200 before
submitting the updated sitemap in Google Search Console.

The built explorer runs on `https://fractal-laboratory.com`. Use `node server.js`
when testing the explorer on localhost.

## Adding a language

The English HTML files at the repository root are the page templates. Register a new language in
`locales/site.cjs` and add its `site.json`, guide content, and `runtime.mjs` under `locales/<language>/`.
The site catalog holds page metadata, translations for static HTML labels, and HTML copy for the
paragraphs marked with `data-copy`. The runtime dictionary covers text that the app generates,
including accessible labels, controls, preset names, and error messages. Keep formula syntax,
option values, and saved settings independent of the display language.

`node server.js` and the Pages build use the same page generator. It writes the locale URLs,
language links, reciprocal hreflang tags, and sitemap from the language registry. English remains
at the original URLs, and every translated page has its own canonical URL. Use `node --test
test/siteLocalizationTests.mjs` to check the generated metadata, navigation, and example permalinks.

## Search and tip reporting

After publishing the site, submit `https://fractal-laboratory.com/sitemap.xml` in Search Console and inspect the home page, User Guide, and Examples. Compare search impressions and clicks by page and query. GA4 also shows visits from other search engines.

Use the GA4 `explorer_open_click` event to count clicks from the User Guide and Examples. The `source_page` parameter distinguishes those pages, and `site_language` distinguishes the localized site versions.

Tips are optional, one-time payments for fractal rendering already provided. Keep the existing `donation_*` event names for GA4 reporting continuity. On the production host, the app records these events:

| Event | What it measures |
| --- | --- |
| `image_download_start` | Save Image started exporting at least one PNG. |
| `donation_prompt_shown` | The inline tip message appeared after a download started. |
| `donation_prompt_open` | The tip dialog became visible. |
| `donation_checkout_click` | The visitor clicked the Stripe link in the tip dialog. |

For the tip events, register an event-scoped GA4 custom dimension for `placement` to report `header` and `image_save` separately. Count sessions with each event, and use successful payments for the site's payment link in Stripe to count completed tips over the same period. Check that GA4's enhanced measurement does not record a new page view for every browser-history change before comparing page view totals.

## Core Rendering Strategy

The app dynamically switches algorithms based on zoom level and resolution.

- Up to about `1e13`: Float64 Mandelbrot (`mandelbrotFloat.mjs`)
- Up to about `1e300`: Perturbation + BigInt fixed-point reference (`mandelbrotPerturbation.mjs`)
- Beyond about `1e300`: Perturbation + extended float exponent (`mandelbrotPerturbationExtFloat.mjs`)

These thresholds vary with resolution. With z0 fixed at zero and Orbit Trap off, Mandelbrot has no fixed zoom cap. Available memory and computation time limit practical zoom.

### Custom deep zoom

The main view and Julia view preserve pixel coordinates in fixed point at deep zoom. Arithmetic formulas can share a high-precision reference orbit. The fixed-point transcendental kernels split large series divisors into a truncating power-of-two shift and a small integer division without changing rounding. Reference and direct CPU paths use exact axis-aligned escape bounds before squaring, and an unrecorded CPU orbit converts to floating point only when a displayed result or an overflow check needs it. Forward differentiation builds bivariate linear approximations (BLA) for eligible intervals, reusing numeric scratch space along each reference orbit. For autonomous perturbation formulas, an exactly repeated fixed-point state can supply the remaining reference points without reevaluating the formula. History, comparisons and trajectory recording keep the original evaluation. Logarithms, arguments, square roots, general powers, modulo, factorial, zeta, and finite series with constant bounds are expanded into the same real operations, and `converge(...)` formulas also track the residual relative to the reference. The expansion supplies only the difference coefficients; the fixed-point evaluator still computes the reference orbit, and a reference outside the range of an expansion is rejected. Formulas that depend on the iteration number or a constant delay cannot restart from the beginning of a reference. When the required precision is at most 46 bits, WebGPU iterates them directly with pairs of single-precision values. Steps that cross folds or denominator clamps are excluded. At very deep zoom, WebGPU compares the radius of intermediate BLA blocks in the current scaled exponent so the radius does not overflow. Remaining steps propagate finite differences, including nonlinear terms. For expressions of the form `z² + g(c)`, the CPU can compute the change in the parameter term once per sample and reuse it throughout the orbit. History reads and conditional branches disable BLA. For supported comparisons, the CPU records the signed distance to the branch threshold in fixed point so the shader can resolve small changes near it.

For a complete non-escaping reference, the renderer can bound the distance from each orbit point using the largest singular values of the two Jacobians and an allowance for nonlinear and rounding errors. WebGPU escape-time renders can include a small center shift in this bound. A nearby reference is used only to classify the whole view as non-escaping. Rendering that needs trajectory points or terminal coordinates still uses the requested center.

At ordinary zoom the GPU evaluates custom formulas directly. When the palette does not need terminal coordinates, the direct shader can return the iteration value, quadrant, convergence flag and Smooth in one 32-bit word per pixel. Large iteration limits retain separate channels. For formulas independent of iteration number and history, the shader checks for exact repeated states after initialization. An Orbit Trap render with one sample per pixel skips replay for pixels that use the solid interior color.

For escape-time rendering the GPU can switch to perturbation above 27 requested bits when pixel spacing is at most `2^-20`. The threshold depends on resolution. Formulas that require numerical estimation generally stay on the direct shader through 30 bits. Direct WebGPU rendering supports dynamic history indices such as `zDelay(n/2)` up to 2,048 iterations. Longer direct runs require constant indices and a maximum delay of 1,024. The deep perturbation path can use longer dynamic histories by processing samples in batches and reusing GPU storage. Combining history with operations that lack a difference formula can require CPU rendering at deep zoom.

For other formulas, including convergence tests, the renderer can estimate a local linear map by probing fixed-point evaluations in several directions. It checks branch decisions, convergence steps and variation in slopes. This numerical estimate is separate from automatic differentiation. The renderer probes up to 4,096 steps and can reuse the local matrices of an exact cycle in an autonomous formula. Eligible shaders can continue from the current orbit point at any zoom depth when the estimate runs out or the trajectory diverges from the reference. The continuation uses floating-point arithmetic and can accumulate error along chaotic orbits. Unsupported formulas and uncertain samples use CPU evaluation.

At deep zoom, escape-time coloring accepts Max iterations up to `1e300` for formulas that depend only on `z` and `c`, such as `z^2 + c`, `z^3 + c` and `exp(z) + c`, and for convergence formulas such as Newton's method. The number of steps actually computed depends on the view: the reference orbit is cut to the digits each step needs, closes on a repelling cycle when it settles on one, and crosses the narrow channel beside a cusp or bulb root in a single map instead of step by step. A view just outside a cusp that takes about 10^100 iterations to escape renders in around a second. The channel map also covers formulas with `abs` folds or `conj`, such as Burning Ship and Tricorn, by following the side of each fold that the reference takes; pixels that would cross a fold inside the channel are handed to another reference. Pixels that spend many iterations away from the reference are recomputed at about double precision, and a pixel is drawn as interior early once its own attracting cycle is confirmed. At shallow zoom, pixels the GPU cannot settle within a step budget are not assumed to be interior: they are handed to idle Web Workers while the GPU is still drawing the rest, and the Workers recompute those orbits from the start in double precision until they escape or are shown to stay. Formulas with folds have regions where orbits neither escape nor settle, however long they run; when most of the sampled orbits stay open at a stage and a few followed much further stay open too, the remaining pixels are sampled in small tiles, and only tiles where at least one sample settles are continued. Pixels left open that way, or after about 10^9 iterations, are drawn as interior but counted separately, and the rendering backend badge shows the number of undecided pixels as its tooltip. Without WebGPU, Web Workers use the same reference and tables in double precision for limits above 100,000; views made mostly of boundary can still take minutes. Iteration counts below 2^23 are exact and larger ones are stored on a logarithmic scale. Orbit Trap, TIA and Orbit Period stop at about 16.7 million iterations for polynomials built from addition, subtraction, multiplication and absolute value, and at 100,000 for other formulas. Views the shared kernel cannot handle fall back to the CPU or report an error. The CPU builds the fixed-point reference and scales offsets before converting them to floating point. The GPU tracks a separate exponent and renormalizes growing differences, including stored history. This removes the previous 949-bit GPU cutoff. Test cases cover zooms up to `1e10000`. Reference cost, memory and numerical stability still limit practical zoom. For escape-time coloring, the GPU combines Smooth and supersampling into one 32-bit result per pixel. Uncertain pixels can retry with up to three additional references before CPU refinement. Convergence coloring retains the terminal coordinates.

The GPU can recompute separated quadratic, Tricorn and Burning Ship trajectories in signed fixed point. This includes `(Re(z) - i*|Im(z)|)^2 + c`, which folds only the imaginary component. For escape-time rendering with 104 fractional bits, the GPU retries uncertain pixels even in small batches. It recomputes a whole batch when more than half its pixels need repair. It uses 104, 195, 234 or 273 fractional bits and reserves at least 48 bits beyond the requested coordinate precision. This path supports a bailout radius up to 64 and input coordinates of magnitude up to 64 per component. Deeper views continue to use scaled perturbation. The fixed-point path can also supply intermediate points for Orbit Trap and the final orbit segment for Orbit Period.

Orbit Trap and Orbit Period use intermediate samples. For Orbit Period and closest-distance rings, the renderer can reuse an orbit summary if the entire trajectory stays within a small tolerance. Otherwise the GPU can return batches of trajectories for CPU coloring and period detection. Triangle Inequality Average (TIA) uses the shared single-precision reference kernel at every zoom level, so a small number of sensitive pixels can differ from the CPU colors. Formulas or frames that kernel cannot handle use a separate certified WebGPU path: the GPU evaluates the orbit and a bounded TIA value with a 48-bit integer significand. A pixel is accepted only when its inside/outside classification and the CPU palette color are unambiguous. At shallow zoom, provably conjugate-symmetric expressions can certify reflected rows together using the union of their actual coordinate intervals. The GPU also certifies triangle and cosine palette quantization directly; ambiguous colors retain the existing precise checks. Within that certified path, uncertain pixels, unsupported formulas, and software GPU adapters use the existing CPU renderer, rather than returning approximate colors. The orbit overlay projects and clips segments in fixed point before drawing them on the canvas.

Deep Buddhabrot and Anti-Buddhabrot keep sampling and display coordinates separate, and WebGPU draws them on its own at any supported zoom, including disk sampling, stepped rendering and Continuous. When both need at most 46 bits (up to about `2.3e9` zoom at a canvas width of 960 px), it uses pairs of single-precision values. For disk sampling with formulas built only from addition, subtraction, multiplication and absolute value, it starts using these pairs at 22 bits (about 68× zoom at 960 px), while the points are still dense, so the same samples keep their shape when zooming further. For deeper views the CPU computes a single reference trajectory in fixed point, and the GPU advances every sample as a scaled difference from it. A sample that drifts away from the reference continues with pairs of single-precision values. This covers the Riemann zeta formulas and history indices that depend on the iteration number as well. Disk samples of `c` do not share a reference, so they keep using pairs at every depth. The renderer falls back to Web Workers with fixed-point checks for a few cases: orbits that stay exactly on an unstable cycle (such as `z^2 + z/c` from `z0 = -1`, and `c/z^(c/z)`), views where many trajectories lose the digits needed to place them on the canvas (such as `fract(z) + 2*c`), and iteration limits above 1,048,576 (100,000 for costly functions such as `sin`, roughly 10,000 for zeta and 4,096 for `zDelay(n/2)`, whose per-iteration tables are larger). The Workers can use WebGPU for rectangular deep sampling at full speed. They project the reference in fixed point once and add the sample offsets in pixel coordinates. Repeated visits to a fixed point retain their multiplicity. The progress display switches to `CPU` or `WebGPU + CPU` when Workers take over.

Costs vary with formula complexity, zoom, orbit length and the amount of CPU refinement. The fast path accepts small differences in Smooth shading to reduce CPU refinement. The numerical checks cannot guarantee identical pixels for arbitrary formulas, particularly near discontinuities, singularities and escape boundaries. Animation preparation for ordinary fractals requires a supported GPU path.

## Main Features

### Fractal Setup

- Fractal Type selector (including presets)
- Julia Set with an independent view reset and a choice of fixed components of `c` (Both, Real Only, or Imaginary Only). Each unfixed component comes from the corresponding coordinate of the initial point.
- Custom Iteration Function input with local variables, reusable definitions such as `f(x) = x*x;`, finite sums and products, nested iteration, numerical integration, and lazy conditions. Editable presets approximate special functions with the same formula syntax. Use `|x|` for absolute value. The in-app formula help lists signatures and limits.
- Editable Newton fractal presets, custom convergence criteria, and a Convergence Basins palette
- Orbit Period palettes color bounded orbits by their detected period. Both support WebGPU for Mandelbrot, Julia, and custom formulas. The main Mandelbrot view uses fixed-point GPU arithmetic at ordinary zoom. Other formulas that depend only on `z` and `c` share one WebGPU kernel at every zoom level. It measures how fast a captured orbit contracts, extrapolates its limit to find the shortest period, and predicts whether the last cycles meet the tolerance. This is a numerical estimate. If too many pixels remain unresolved, the renderer uses the earlier formula-specific checks. The GPU can share conjugate rows for Sine, Cosine and Tangent when the coordinates match exactly, including each subpixel. Other formulas use WebGPU to classify clear early escapes or convergence. CPU Workers check unresolved pixels at the original precision. Orbit Period has no upper limit on the period. Detection needs at least three cycles within **Max iterations**. At ordinary zoom it compares the end of the orbit with an absolute tolerance. When magnified up to double-precision depth, formulas that depend only on `z` and `c` also accept an orbit that is still converging, if the gaps over four successive laps shrink like one linear map. At deep zoom, when an orbit returns close to its starting point, it compares the returns relative to that distance, so a minibrot and the disks attached to it get different numbers. Interiors that have not settled within **Max iterations** are gray; raising it resolves more of them, mostly near the edges. Colors repeat after 65,536 periods. Orbit Period (Labels) overlays a number where it fits inside the region. While zooming or dragging the main view, the previous frame follows the gesture. WebGPU renders the new view with the selected settings when the gesture ends. At deep zooms the renderer can switch to scaled perturbation or CPU evaluation.
- Fixed Components of z0 (Both, Real Only, Imaginary Only, None) chooses which initial components come from the inputs. The remaining components come from each pixel or Buddhabrot sample. A variable z0 uses the custom renderer and the fallback sampling disk for Buddhabrot Initial View.
- Max iterations control
- Numeric settings reject values beyond what the renderer can represent and show the limit below the field: Max iterations `1e300`, Zoom about `1e5050440` (at a canvas width of 1,920 px), z0 `3.4e38`, Escape R and Orbit Trap distances `1.8e19`. The limits are defined in `inputLimits.mjs`.

### Rendering Quality and Display

- Fractal GPU toggle for WebGPU acceleration
- Hi-DPI toggle
- Smooth coloring toggle and Escape Radius input
- Supersampling selector (OFF, 2x2, 4x4, 8x8, 16x16, 32x32)
- In **Coloring**, select a swatch. Hover over a swatch to see its name. Use **Palette editor** to adjust it. Presets stay fixed. The first edit selects the corresponding **Custom** swatch. Edits from Mandelbrot through Pure W/B share one RGB waves slot. Stripe and Grid share the **Two-Color Pattern** slot. Convergence Basins has its own slot. Both Orbit Period presets share one slot with **Show labels**. Permalinks retain these settings. Older links that also stored a maximum period still open, and that value is ignored. **Reset Palette Editor** restores all customizations in that editor without changing the current view.
- **Stripe** and **Grid** accept conditions using iteration count `n` and sign code `s` (1 for matching signs, 2 for opposite signs). For example, `n % 6 < 3 && s == 1` combines bands with the sign test. Use arithmetic, comparisons, parentheses, `!`, `&&` and `||`. Press Enter or leave the field to apply.
- **Orbit Period** palettes have saturation and lightness sliders. **Convergence Basins** has a saturation slider. **RGB waves** starts with Mandelbrot. The source palette supplies the RGB curves. Adjust amplitude, median, phase and cycles together or per channel. For solid colors, increase amplitude from zero to introduce waves.

### Orbit and Detail Overlays

- Orbit overlay toggle
- Orbit drawing mode selector (Lines+Dots, Lines, Dots)
- Orbit point gradient toggle based on iteration ratio
- Hover detail popup toggle

### Orbit Trap Controls

- Enable **Orbit Trap** and choose Cross, HSL or TIA from **Rendering style**, or adjust the shape and mode. Its **Coloring** swatches change only the color pattern. Use its **Palette editor** to adjust colors and cycles. Switch Orbit Trap off to return to the previous palette.
- Shape selector: ring, cross, point, line, parabola, triangle, square, bitmap
- Data mode selector: closest, farthest, average, first capture, TIA, N-th step
- Size, angle, color pattern, center position, threshold, start iteration controls
- Optional bitmap file input with live preview for bitmap-based trapping

### Buddhabrot Controls

- Buddhabrot mode selector (Buddhabrot / Anti-Buddhabrot)
- Normal fractal / Buddhabrot selection under Buddhabrot in Settings; switches images without starting sampling
- Always-on Realtime Navigation: drag, wheel/trackpad zoom, or two-finger pinch on a rendered main or Julia Buddhabrot
- Continuous toggle: accumulate samples until Stop (Samples updates independently of the canvas)
- At full speed, WebGPU and deep WebGPU + CPU refresh the canvas about once per second, with the latest density shown at completion or Stop. Render Slowdown keeps its step-by-step display.
- Fixed Samples toggle: lock the previous render’s sample sequence and sampling range across pan/zoom (separate main/Julia sequences); Render Buddhabrot reuses the seed; Regenerate seed chooses a new one
- Sample count input (computed sample total in Continuous mode)
- Sampling range selector: Current View (default) or Initial View; Initial View samples uniformly inside a disk derived from the formula and initial z0. For a proven affine parameter term with first iterate `z1 = a*c + b`, its center is `-b/a` and its radius is `Escape Radius / |a|`. If this cannot be determined safely, it falls back to center (0, 0), radius 4. Julia samples initial z0 inside the origin-centered Escape Radius disk. The sampling disk is independent of display position, zoom and aspect ratio; Fixed Samples locks the chosen disk and seed. Orbit hits map to the current view on both CPU and GPU.
- Buddhabrot GPU toggle
- Render Slowdown and Points per Batch: animate one step per active trajectory on either backend; a slowdown of zero ignores the batch size and keeps full-speed rendering.
- Buddhabrot palette selector
- Band mode selector for both Buddhabrot and Anti-Buddhabrot (per-trajectory / per-point; defaults to per-trajectory)
- Automatic exposure meters occupied pixels to keep brightness stable across sample counts and density ranges, with the same mapping on CPU, GPU, and stopped frames. Black background is excluded; Default exposure keeps background noise dark and bright orbits visible. Brightness adjusts exposure (0.05–6, default 1.0); Gamma adjusts midtones and contrast (0.1–20, default 1.5) independently of automatic metering.
- Brightness and gamma controls with reset buttons
- CPU render speed delay slider with reset button
- CPU points-per-batch slider (default 64, maximum is min(Samples, 1024), or 1024 in Continuous mode) for concurrent trajectories across all workers; each advances one step per render delay, with reset button
- Render and Stop actions

GPU Buddhabrot uses sample queues for every GPU-supported iteration
function, including Julia, Anti-Buddhabrot, iteration-dependent expressions and
`zAt`/`zDelay` history. The first pass draws orbits that end within 8 steps and
queues the coordinates of the rest. A search pass then finds each orbit's
length, and a replay pass reinitializes the full iteration/history state and
determines every orbit hit and palette band using the configured iteration
limit. In both passes a free lane takes the next sample, except for dynamic
history, where lanes advance together. No Mandelbrot-specific interior
approximation is used in these passes; an orbit is treated as periodic only when
its state repeats bit for bit. Histogram overflow is detected after each group,
and affected renders restart with checked additions. Small jobs use a
single-pass GPU path. Completion
waits are grouped with a bounded queued-work budget. Normal finite GPU renders
display partial results about every second; preview reads retain the integer
histogram so their timing does not change the final density. Interactive density
readback is grouped into 16ms intervals, and the final result is always read back.

Enable **Continuous**, then select **Render Buddhabrot** to keep adding samples
without a finite limit. Changing Continuous does not restart or stop the current
render; the selection applies to the next Render, navigation or render-setting
change. CPU results update about every 100ms at full speed (or each configured
delayed presentation); GPU density is accumulated and displayed every second.
Finite and Continuous CPU rendering share the same 100ms full-speed display
cadence and always publish remaining density at completion. Configured delayed
presentation is preserved. Both modes retain one calculation job, reusing workers
and GPU pipelines. Samples becomes read-only and shows the computed total about every 500ms,
with a final update on Stop. Render time shows the elapsed duration when a
Continuous render is stopped. Julia Buddhabrot uses the same Render time display:
finite renders update on completion and Continuous renders update on Stop. Turning Continuous off restores the prior finite
sample limit. Render, navigation and render-setting changes start a fresh density
map and reset the current render's count. Reset All Settings turns Continuous off.

**Fixed Samples** retains the immediately preceding render’s random seed and
sampling range when enabled (or initializes them on the first render if none
exists). Pressing **Render Buddhabrot** while locked reuses the saved seed and sampling
range. The **Regenerate seed** button to the right of Fixed Samples chooses a new
seed and starts a new render while keeping the saved sampling range.
Pan and zoom change only the display projection. CPU and GPU retain all accepted
orbit points up to escape or Max iterations, including offscreen points and
points that overlap in the current view. Pixel overlap does not terminate an
orbit: later motion can become visible after zooming, and later palette colors
still contribute even at a stationary point. This also applies with Fixed Samples
OFF; long nonescaping orbits can take more time to draw. CPU and GPU
replay the same deterministic coordinate sequence without storing every pair. The
Workers split that sequence, so their number does not change the samples.
GPU accumulation keeps carry words for overflowing integer counters, combines
repeated contributions to the same two pixels locally, and converts density on
the GPU before readback. These operations retain every orbit point and palette
contribution without frequent full-image transfers to the CPU.
Enabling Continuous temporarily disables Fixed Samples while preserving its ON/OFF
setting, saved seeds, and sampling ranges. Press **Stop** to edit Fixed Samples while
keeping Continuous enabled and the current image visible. When Fixed Samples is ON,
regenerating the seed restarts Continuous rendering. Starting another Continuous
render locks the controls again.
When Fixed Samples is ON, Continuous draws fresh samples from the locked sampling
range, even after panning or zooming the display. Turning Continuous OFF resumes
the saved finite sample sequence.
Increasing Samples evaluates more coordinates from the same sequence. Switching
CPU/GPU keeps the sequence. Rounding still differs between them, so isolated points
of chaotic orbits can move. Changing Sampling Range preserves the Fixed Samples
ON/OFF setting and clears the saved sequences and ranges for both main and Julia views so
the selected range applies to the next render. Reset All Settings disables Fixed Samples.

While Buddhabrot is shown (including a stopped image), changing Palette, Buddhabrot Mode,
Band Mode or Sampling Range immediately starts a new render. Changing Samples
only changes the limit for the next Render or navigation; it does not restart
the current render. These controls do not start Buddhabrot
when the ordinary fractal view is shown.

Realtime Navigation pans and scales the current image immediately. When movement
pauses, or when you release a drag or pinch, it renders with the configured
Samples, canvas resolution, supersampling and iteration limit. Releasing a drag
at a view that is already rendering does not restart it. Long finite renders
show progress; Continuous uses the Samples counter. Wheel zoom anchors to the
pointer; pinch zoom anchors to the fingers' midpoint and also supports panning.
Stop freezes the current image. Clicking without moving does not stop or restart
the renderer. Both normal fractal and Buddhabrot canvases show a grabbing cursor
while dragging. With Orbit enabled, a stationary click or single-finger tap pins
the orbit; clicking/tapping its marker again releases it, including on Julia
Buddhabrot. Drags and pinches do not toggle orbit pins.

Interaction reference: [Buddhabrot Explorer](https://heledron.com/misc/buddhabrot/).
Navigation reuses this project's CPU/WebGPU renderers.

### Navigation, Export, and Session Flow

- Fullscreen toggle
- Reset All Settings action
- Save Image action
- Prepared animation with duration and frame-rate sliders, pause, seeking and MP4 export
- Moves to small copies of the set, nearby or at random (**Explore** > **Mini Copies**)

Apply coordinates at the lower left of the canvas (under **Navigate** in the settings on mobile). Open **Animation**, set the duration and frame rate, then select **Prepare**.
When Buddhabrot is displayed, preparation renders Buddhabrot frames using the
current formula, Max iterations, Samples, Supersampling, palette, mode, band mode,
sampling range, Fixed Samples, brightness/gamma and Buddhabrot GPU selection.
Each frame uses a finite sample budget; with Continuous ON this is the Samples
value saved before enabling Continuous, and all frames share one random seed.
Fixed Samples keeps its saved seed and sampling range. In live CPU and WebGPU rendering,
**Render Slowdown** displays a trajectory one step at a time and **Points per
Batch** sets how many trajectories can advance together. A slowdown of zero
keeps the full-speed renderer. Prepared animations always run at full speed. Automatic iteration/density adjustment
is available for ordinary fractal animation. Playback retains Buddhabrot View;
after completion or Stop, both image choices are available and canvas pan/zoom resumes
from the displayed frame with the prepared Buddhabrot settings. The normal
Buddhabrot renderer rebuilds editable density at that held view, so Brightness
and Gamma changes work again. Prepared images remain available for replay until a
setting or view changes. Selecting Normal fractal retains the current image until the ordinary
renderer presents its replacement, avoiding a blank white transition. Changing
Buddhabrot settings invalidates the prepared animation.
Preparation renders the entire path at the current resolution, iterations, smooth
coloring, and supersampling settings. The percentage reaches 100% after all frames
have been saved; **Play** then starts at the initial view, pans to the target, and
zooms in. Playback uses the saved images without recalculating the fractal, and decodes up to four
images ahead (fewer on very large canvases) so decoding overlaps instead of delaying each frame.
**Pause** holds the current frame, **Play** resumes from it, and the **Playback position**
slider shows any frame; dragging it during playback holds the picture and continues from the
chosen position. After the last frame, **Play** starts from the beginning.
After playback is paused partway, **Return to view before playback** goes back to the
destination. It shows the saved final frame when available and otherwise redraws the view.

Ordinary fractal frames are computed, colored and compressed losslessly by up to
six module workers, each with its own WebGPU device. The count follows the CPU cores
and the canvas size. The workers stay ready for one minute, so preparing again starts faster.
Images are encoded on the GPU (`webpGpuEncoder.mjs`), which also paints colors that depend only
on the iteration value and orbit traps other than images; pixels the GPU cannot decide fall back
to JavaScript coloring, and very large images to the JavaScript encoder (`webpEncoder.mjs`).
When lossless WebP takes more than one byte per pixel on frames of at least 16,384 pixels,
the worker also tries indexing up to 32,768 opaque colors and coding the color indices
with rANS (`indexedFrame.mjs`). It keeps the indexed frame only if the entire frame,
including the color table, is smaller. Each frame can be decoded independently.
Frames colored on the page itself (Buddhabrot, no worker GPU) stay PNG, as do canvases above about
8.4 million pixels, where four decoded images exceed the budget and PNG decodes faster.
Deep custom-formula frames that share a center and lie within a
factor of 256 in zoom also share one reference orbit and skip table. When workers
cannot use WebGPU, the page computes the frames itself. Frames finish out of order
but are written in order, and the number waiting is bounded. Images are appended to one OPFS
file instead of opening and committing a file for every frame. Ready/100% waits
for the final file commit; Stop and failures drain pending encoders and writes
before removing partial storage. Playback reads frame slices from one immutable
file snapshot. Resolution, samples, iteration limits and frame rate are retained.
Ordinary GPU animation omits unused escape-coordinate readback and memoizes exact
deep-zoom reference calculations in a bounded 32 MiB/64-entry cache. Buddhabrot
animation reuses its GPU sampling pipelines, readback staging buffer, density
arrays and canvas, and uses full-frame exposure mapping without sparse-update
bookkeeping. CPU Buddhabrot also reuses complete orbit points and rejected-sample
classifications while seeded sampling bounds remain identical (Fixed Samples or
Initial View). Its 32 MiB budget is divided across workers; trajectories that do
not fit are recomputed in full. Cache keys include sampling, iteration, formula,
seed and Julia settings. Stop/worker release clears the cache, and replay retains
the original Float32 flush boundaries. Progress updates only lock controls when
entering the busy state.

**Duration** (10 seconds to 20 minutes) sets the whole length, including the initial pan, at any depth, so
the frame count depends only on the duration and frame rate. Until you move the slider it is chosen
automatically, marked **(auto)**: long enough for the zoom to stay within ×1,000 per second, from 15
seconds (up to about 1e18) to 1,200 (from about 1e3570), and shorter when that many frames of the current canvas size and
frame rate would not fit in the temporary storage limit. Detailed frames can take several times the assumed space, so
when a long automatic animation might exceed the limit, **Prepare** first measures 64 frames along the path and shortens
the duration to fit. A duration you chose is never changed. **Reset animation settings** returns to the automatic value.
Links store only a duration you chose; links without one use the automatic value.

The pan takes at most a quarter of the duration. The zoom starts and stops with the same acceleration at every
duration and depth (`ZOOM_PROFILE` in `animation.mjs`). If that alone cannot cover the distance in time,
only the middle 40% of the zoom speeds up further. Zooms slower than about ×1.5 per second use a gentler
acceleration to avoid a sudden start. The line below the sliders shows the frame count and the largest
zoom change per second.

**Save video (MP4)** encodes the prepared frames without rendering them again
(`animationVideo.mjs`): H.264 through WebCodecs, High profile when available, a key frame
every two seconds and a variable bit rate targeting 8 bits per pixel per second at 30 fps
(6.5 Mbps at 1020 × 800). The index precedes the data, so playback can start while loading. Videos have no
sound. Sizes are rounded down to even numbers and reduced to fit H.264 level 5.2 (for example,
4096 × 2304). H.264 halves the color resolution, so pixel-sized color detail is softer than on
the canvas; saving needs a browser with WebCodecs H.264 encoding.

**Stop** cancels preparation or saving; saving can be repeated because the prepared frames remain. Changing rendering settings, duration, frame
rate, coordinates, or canvas resolution requires preparation again. Unapplied
coordinate text is not used as the target. Check **Animation** to see why preparation is unavailable.

**Auto adjust iterations & density** is ON by default. When enabled, **Minimum
iterations** defaults to 1000 if left empty; the maximum is the applied target's
Max iterations. A minimum at or above the target makes iterations constant, even
when the target is below 1000. Palette density uses the analyzed starting-depth
value during the initial pan and ends at the target value (including negative
values). Iterations follow the number needed at each depth and can fall again. Density
moves in one direction within the range between 0 and the target. The final frame uses
the exact target settings. Equal start/target zoom uses the target settings
throughout; zoom-out paths use the same start-to-end adjustment rules.

Preparation first analyzes 17 evenly spaced logarithmic zoom depths at the target
center, with a probe image of at most 192 pixels on its long edge and smoothing and
supersampling disabled only for analysis. The need at a depth is the iteration count that
leaves unescaped at most 2% of the area inside the set (and at most 1% of the escaping probe
pixels), plus 10% headroom. Where almost every pixel escapes, a higher limit costs little, so the
target's Max iterations is used. Each interval between two probes uses the larger need of its
ends instead of interpolating: the need rises in steps near minibrots, and a lower limit would
paint escaping pixels as inside. The last interval always uses the target's Max iterations.
**Minimum iterations** is a lower bound, so the first frames can use more. With fewer
than 32 escaped samples, the previous depth's value is kept.
Palette density matches the escape-count spread, with fixed endpoints, monotonic
regression and cubic interpolation; insufficient data uses a smooth depth-based
fallback. This approximates
detail and color-band density within the allowed ranges; it cannot guarantee
identical appearance or preserve every tiny feature. Stripe, Grid and Orbit Trap
keep their existing density-independent coloring. Full frames keep the configured
resolution, smoothing and supersampling. Analysis occupies the first 10% of
progress and can be stopped; 100% still requires every frame to be saved.

Changing automatic adjustment or its minimum invalidates preparation. Animation
Settings reset restores automatic adjustment to OFF and clears the minimum.
Target iteration/density controls retain their configured values during analysis
and playback.

Ordinary fractal animation requires WebGPU. Buddhabrot animation also supports
CPU rendering. Both require browser temporary storage (OPFS and Web Locks).
Enable **Fractal GPU** to prepare ordinary fractal animations. Julia animation remains unavailable. Ordinary fractal settings
unsupported by the GPU cannot be prepared. Lossless
frames are stored temporarily with a limit of 32 GiB or 80% of the space the browser can allocate,
whichever is smaller. Chrome reports about 10 GiB of free quota regardless of the disk, so larger sizes are checked by
extending an empty file. If the disk fills up while preparing, preparation stops and its files are deleted. Buffer limits and a 128 MiB decoded-image budget are checked
without reducing quality. Temporary frames are deleted on invalidation; abandoned
sessions are cleaned on the next visit without deleting another tab's active data.

Animation checks: `node --test test/animationTests.mjs test/animationVideoTests.mjs test/animationBuddhabrotTests.mjs test/buddhabrotAnimationCacheTests.mjs`. With the local server
running, open `test/test.html?suite=animation`, `test/test.html?suite=animation-playback`, `test/test.html?suite=buddhabrot-animation`
and `test/test.html?suite=gpu-resources`
in a WebGPU-capable browser for GPU and storage integration tests.

### Coordinates and Diagnostics

- Manual Real, Imaginary, and Zoom text inputs
- On desktop, the inputs and Apply Coordinates sit at the lower left of the canvas and can be collapsed; on mobile they are under **Navigate** in the settings. Enter also applies them. Reset Coordinates is below Iteration Function
- Render time for the main fractal includes GPU queueing, any CPU retry, coloring and the final canvas draw. During interactive GPU navigation it starts at the latest view request. Browser compositing and display refresh occur separately.
- During canvas navigation, quick renders keep the previous Render time until 400 ms after the last input. Other renders in rapid succession, such as slider changes, also show only the last Render time. If rendering is still in progress after the 500 ms cooldown, the percentage and the canvas indicator appear together. The display delay is not included in Render time.

## Key Files

- `index.html`, `index.js`, `style.css`: UI and application orchestration
- `worker.js`, `workerLoader.mjs`, `workerContext.mjs`: parallel rendering infrastructure
- `animationGpuSession.mjs`, `animationFramePool.mjs`, `animationFrameWorker.mjs`, `animationFrameRenderer.mjs`, `animationReference.mjs`: parallel Prepare rendering for animations, sharing one reference orbit between workers
- `fxp.mjs`: BigInt fixed-point arithmetic utilities
- `sharedCalculations.mjs`: shared high-precision Mandelbrot calculations
- `referencePointProvider.mjs`: perturbation reference-point caching
- `mandelbrot*.mjs`: Mandelbrot renderers (CPU/WebGPU/custom)
- `orbitWasm.mjs`: generates a WebAssembly orbit loop and its derivative from the parsed formula for `rebasedCpu.mjs`
- `orbitLanes.mjs`, `orbitCapture.mjs`, `orbitAtlas.mjs`: advance several long orbits side by side, prove that an orbit is captured, and skip ahead with remembered maps
- `longPixels.mjs`: hands pixels the GPU could not settle to Web Workers
- `rebasedCpu.mjs`: double-precision CPU counterpart of the shared deep-zoom kernel, loaded by workers for long iterations
- `settingsState.mjs`: settings and permalink encoding. Links store coordinates in binary and list only the settings that differ from `LINK_FIELDS`, whose order and defaults must not change (append new settings at the end). Long links go in `#params=` so they are never sent to the server. Links work up to about `1e57000`
- `palette.js`, `buddhaPalettes.mjs`: color systems
- `functionPresets.mjs`: built-in function presets

## Rendering resources

CPU Workers match the browser's reported logical core count and send up to four
16×16 tiles per message. Expensive deep-zoom, high-iteration and supersampled
tasks remain separate to keep progressive rendering responsive. Orbit Trap
configuration and bitmap data are sent only when changed; angle and bitmap-size
calculations are cached. Custom expressions allocate iteration history only when
they use `zAt`, `zDelay` or `delayZ`. With supersampling OFF, expensive custom
expressions reuse matching iteration steps for Orbit Trap; divergent trajectories
fall back to the original evaluator, and cached steps are limited to 4096.

Detailed CPU/GPU timing diagnostics are removed. Rendering duration display,
animation pacing, stop polling and UI throttling use `Date.now()`.

Custom renderers reuse buffers for equal pixel counts and smooth settings,
combine readbacks when the device buffer limit allows it, and retain up to four
compiled pipeline variants. Shader output and all palette channels are preserved. Standard Mandelbrot
also reuses equal-sized buffers across renders and supersampling changes. Output
channels are cleared once at the start of a new render; intermediate perturbation
passes keep their accumulated results. Resizing replaces only affected buffers.

## Testing

Run the normal Node regression suite (no browser or benchmark diagnostics):

```sh
node test/runTests.mjs
node test/runTests.mjs --extended  # full Worker formula/palette combinations and color timing diagnostic
```

The normal suite retains every formula, both Buddhabrot modes and band modes, all
palettes, and seeded CPU/precision/state regressions. The extended suite retains
the complete cross-product of Worker color settings. Do not glob browser modules
with `node --test`. Browser regressions have a single entry point at
`http://localhost:3030/test/test.html`. Select the affected mode; the Buddhabrot
GPU preview and universal GPU suites default to core regressions. Use
`?suite=buddhabrot-gpu-preview&case=all` for all deep orbit models and
`?suite=buddhabrot-universal-gpu&case=all` for all fixed-point oracle cases,
including experimental special functions and histories. The index also links the
separate admission, scheduling, product Worker, compact integer capacity/overflow, and exact deep-zoom input checks (the latter checks both center and zoom).
Run these detailed checks when changing the corresponding renderer. Benchmarks,
legacy whole-preset parity and diagnostics are explicitly selected, not part of
normal Node validation.

The same suites also run from the command line in headless Chrome. They use a
fixed copy of the working tree on a free port, so files can be edited meanwhile
and the server on port 3030 is not needed. A failure prints the page output and
the console errors, and the exit code is 1.

```sh
node test/runBrowserTests.mjs --list
node test/runBrowserTests.mjs --jobs 3 gpu-resources rebased-deep-zoom:period canvas-redraw
```

`SUITE:CASE` passes `?case=`. Run timing suites without `--jobs`.

For changes that affect rendering performance, compare the current working tree
with the pre-change renderer using Chrome and Node.js 22 or later. The command
uses a temporary browser profile and leaves the Git working tree and index in place.

```sh
node test/renderPerformanceBenchmark.mjs                   # HEAD → working tree, hardware WebGPU
node test/renderPerformanceBenchmark.mjs --baseline HEAD^  # after committing
```

The default run takes about one to two minutes and needs no case list:

1. It scans every WebGPU case that can reach a changed module with a few pairs.
   If no module differs, it stops immediately.
2. It measures the cases with a possible difference or a different output again,
   largest first, for up to `--budget` seconds (default 60).
3. It repeats the remaining differences on a fresh page, because JIT state can
   bias every pair of one page in the same direction.

The report lists only what needs attention: `FAILED`, `SLOWER`, `OUTPUT CHANGED`,
`FASTER`, `NOT CONFIRMED` (the budget ran out) and `UNCLEAR`. Each change is the
median after/before ratio of paired renders with a 99% interval; less than 3% or
0.1 ms counts as the same. `no sign of change` is the result of a short
measurement, not proof of equality: a slowdown of about 10% can still be missed
in noisy cases. Name such cases explicitly to measure them longer.
`OUTPUT CHANGED` gives the number of different pixels and example coordinates.
`CPU agrees with before 0/64, after 64/64` tells which revision is right: up to
64 of the changed pixels are calculated directly on the CPU. Use
`--check-cpu` to check sampled pixels of every measured case even when the output
did not change. Pixels whose CPU result changes when the view moves by 1/1000 pixel
have no meaningful value to compare; they are counted separately. For Orbit Period,
a pixel that the CPU cannot settle within the iteration limit is calculated again
with ten times as many iterations. `AFTER IS LESS ACCURATE` marks changes where
the new revision matches fewer pixels than the old one; it is omitted when most of
the checked pixels have no meaningful value. A mismatch is a
lead, not proof of a GPU error: the CPU uses double precision at shallow zoom.
A case that only one revision can render, including one with a WGSL error, is
reported without stopping the others. `Not measured by these cases` lists changed
modules that no case loads, such as the UI.
`FIRST COMPILATION` compares the pipeline creation time of the shaders that differ,
with the shader cache of the OS bypassed. Users wait for it once per formula, and the
render times above do not include it. Shaders whose code grew the most are measured
first, for up to half of `--budget`. Changes of at least 25% and 30 ms are listed.
The full result, including every
sample, is written to the Git-ignored `local/render-performance-last.json`.

```sh
# Named cases skip the scan; patterns are scanned first.
node test/renderPerformanceBenchmark.mjs --cases burning-ship-period-195,mandelbrot
node test/renderPerformanceBenchmark.mjs --cases 'boundary-*,deep-trap-*' --verbose
# Views at 5,000 iterations where the iteration count varies widely between pixels.
node test/renderPerformanceBenchmark.mjs --cases 'uneven-*' --check-cpu
# CPU renderer. Also use it after changing the CPU loops or the workers.
node test/renderPerformanceBenchmark.mjs --backend cpu
```

To find the commit that changed the speed or the output, measure a range. Each
commit that touched the renderer is measured, code shared by neighboring commits
only once, and only the commits that made a difference are listed.

```sh
node test/renderPerformanceBenchmark.mjs --history ee4eec5~6..HEAD --cases burning-ship-period-195,mandelbrot
node test/renderPerformanceBenchmark.mjs --history HEAD~10 --cases 'deep-trap-*'  # up to the working tree
```

To reproduce a report that comes with a shared link, open the link in the real app
of both revisions, or of every revision in a range:

```sh
node test/renderPerformanceBenchmark.mjs --permalink 'http://localhost:3030/?params=...' --baseline HEAD^
node test/renderPerformanceBenchmark.mjs --permalink 'http://localhost:3030/?params=...' --history HEAD~10
```

Each revision is opened once before timing, so that a shader cache left by earlier
use does not favor one of them. It reports the first render, redraws, renders that do not finish within `--budget`
seconds, images of a single color, console errors and different pixels. The
images are saved in the Git-ignored `local/render-performance-view/`, which each
run replaces. Set the window size with `--viewport 1174x936`.

To get a view with detail at a chosen depth, find the nucleus of a small copy of the
set. The command prints its coordinates, its period and a link that opens the copy:

```sh
node test/findNucleus.mjs --zoom 1e3000                                 # z^2 + c
node test/findNucleus.mjs 'sin(z^2) + c' --zoom 1e600 --count 3 --seed 2
node test/findNucleus.mjs 'c*z*(1-z)' --z0 0.5,0 --zoom 2^5000 --json
```

It works for formulas that depend only on `z` and `c` and start at a critical point
(where the derivative in `z` is zero for every `c`). The time grows with about the
cube of the depth: `z^2 + c` takes 0.2 s at 1e3000 and a few seconds at 1e10000 on an Apple
silicon Mac. For copies deeper than about 1e285, open the link with GPU rendering on.

When the pre-change code already has uncommitted edits, save its rendering
modules before making the change and compare with that snapshot afterward.

```sh
benchmark_dir=$(mktemp -d)
node test/renderPerformanceBenchmark.mjs --save-baseline "$benchmark_dir/before"
# Edit the renderer.
node test/renderPerformanceBenchmark.mjs --baseline-snapshot "$benchmark_dir/before" --backend all
```

`--backend all` runs CPU, hardware WebGPU, and SwiftShader in sequence. CPU and
SwiftShader scan only the basic cases unless `--cases` is given. `--rounds N`
measures every selected case with a fixed number of pairs, without a scan. Use
`--list` to discover cases and `--help` for the options. Set `CHROME_BIN` when
the executable is outside the usual Chrome or Chromium installation locations.
The browser and adapter type are verified before reporting each GPU run.


Use `--target REV` to measure the specified committed revision instead of the
working tree. Both sides are extracted with `git archive` using the current
benchmark harness; there is no checkout, reset, or change to the index.
For example, even while the working tree has edits:

```sh
# Measure the pre-change commit (both sides are HEAD).
node test/renderPerformanceBenchmark.mjs --target HEAD --backend native --cases mandelbrot-direct,buddhabrot
# Compare two committed revisions.
node test/renderPerformanceBenchmark.mjs --baseline 65c64c9 --target HEAD --backend native --cases mandelbrot-direct,buddhabrot
# Compare the current working tree to HEAD, without updating best scores.
node test/renderPerformanceBenchmark.mjs --baseline HEAD --backend native --cases mandelbrot-direct,buddhabrot --no-record
```

Cases measured beyond the scan are also compared with the previous best
completion time, GPU compute time (when timestamp queries are available), and for
Buddhabrot the median Samples/s. The report shows the old best and its
12-character commit hash when the target is more than 5% slower than it; `--json`
contains every score and difference. The first comparison for a condition has no
previous best. Older timing-only
JSON reports under `docs/benchmarks` are not imported without output fingerprints.
Full commit hashes, raw measurements, quality results and both revisions are available with
`--json`.

Best scores are saved automatically in the Git-ignored
`local/render-performance-best.json`; use `--best-file PATH` for a separate
record or `--no-record` to read without updating it. Each case is keyed by
machine, OS, Node/Chrome version, adapter/backend, timestamp support, exact
formula/view (including fixed-point integers), workload, resolution, iteration
limit, seed, other case settings, warmup and measured pair counts. Different
conditions create separate records rather than overwriting previous ones.
The best is the fastest observed matched-run median, not a guarantee against
timing variation; use multiple measured pairs for meaningful records.

Only an actual archived commit can set a best score; a clean working tree is
measured from its immutable HEAD. Modified working trees and saved snapshots
can still be timed and compared, but cannot be recorded under a commit hash.
The committed comparison side can establish or update its own record even
when the other side is modified. Before updating, the harness requires exact
matching renderer output fingerprints: RGBA and period labels where returned,
otherwise the raw iteration/smooth/sign/escape/Orbit Trap channels; for
Buddhabrot, seeded RGB density, or the ordered projected visits of the deep
trajectory cases. Fingerprinting is outside the measured time; deep
trajectory verification uses a separate run of the same seeded samples.
Output mismatches, unavailable comparisons, changed recorded fingerprints or
failed runs cannot replace a best score. Timings are still shown for a successful
run with an output mismatch. In particular, time-dependent CPU Buddhabrot
chunk boundaries can change Float32 summation by a few ULPs without changing
the displayed RGBA; those cases are deliberately not recorded. This is a
conservative equivalence check on renderer output, not a substitute for the
separate CPU/GPU image and precision regressions. For an intentional change in output, use a new
`--best-file` rather than replacing past records. Saved snapshots and older
revisions still need to be compatible with the current harness.

Deep zoom cases default to a zoom of `1e45` and 256
iterations unless the case specifies its own view or limit. Check the settings
in `--json` for the exact workload. The two deep Buddhabrot cases measure
trajectory computation and projection for 1024 seeded samples in the current
view, excluding histogram accumulation and display. `deep-anti-buddhabrot`
keeps every visit. `deep-history-buddhabrot` rejects every orbit.

```sh
node test/renderPerformanceBenchmark.mjs --baseline-snapshot "$benchmark_dir/before" --backend all --cases deep-tricorn,deep-sine,deep-smooth-ss,deep-trap,deep-period,deep-anti-buddhabrot
```

Compare `history-direct` with `mandelbrot-direct` at ordinary zoom. At
`1e100`, use `--cases deep-core-history,deep-core-mandelbrot-control --max-iter 3000`
to match the iteration limits. Use `deep-trap-triangle`, `deep-trap-parabola`,
and `deep-trap-escaped-average` with `--max-iter 1000` to compare readback
for bounded and escaping orbits.

For reference preparation, use `deep-prep-parameter-sine-cold`,
`deep-prep-parameter-julia-cold`, `deep-prep-branch-trap-cold`,
`deep-prep-branch-period-cold`, `deep-prep-dependent-sine-cold`,
`deep-prep-dependent-tan-cold`, and `deep-prep-dependent-zeta-cold`.
These cases shift the real center by 2⁻¹⁶ per pair so an exact reference
cannot carry over. A nearby reference can still qualify for the non-escape
test. Compare the first pair with subsequent pairs for `deep-pan-sine` and
`deep-pan-control` at `1e350`, or `extreme-pan-sine` and `extreme-pan-control`
at `1e500`. The real step is 2 raised to the negative `centerRealStepBits`
power when it is too small to store as a JavaScript number.
Use `deep-core-sine-extreme` and `deep-core-zeta` to
measure repeat rendering with the same center instead. Compare wall and GPU
timings separately: changes to reference preparation can improve the former
without changing the latter.

Use `deep-orbit-radius-period-85` / `deep-orbit-radius-period-86` and
`deep-orbit-radius-ring-85` / `deep-orbit-radius-ring-86` to compare
orbit readback on either side of the former fixed sharing radius.
The `-ss2` cases exercise the same frame with 2×2 supersampling.

Use `--cases deep-fold-precision-edge-a,deep-fold-precision-edge-b` to
compare two exact 835×440 frames on either side of the old 156-bit cutoff.
The second asks for 157 bits. Append the `-mandelbrot` controls for the same
view, or run the WebGPU rendering diagnosis to verify the GPU actually
resumes from the checked fixed-point prefix and matches direct CPU samples.

Use `--cases deep-burning-ship` for the boundary at approximately `3.0585e17`
zoom with 1,000 iterations, Smooth on and supersampling off. This benchmark
preserves the 73-bit precision request of a 1,024-pixel-wide view at smaller
resolutions. It measures final rendering including any CPU refinement.

Use `--cases deep-fold-imag,deep-fold-inside` for the imaginary-axis fold
at approximately `2.367e7` and `2.125e8` zoom. These cases use 1,000 iterations,
Smooth on and supersampling off. The second view is mostly non-escaping.
The benchmark times the renderer. Use the GPU canvas redraw test to check
the interactive Render time display.

Use `--cases medium-branch,medium-history,medium-zeta` to test the switch to
perturbation at `1e6` zoom. On revisions without GPU support for the expression,
these cases measure the single-thread CPU renderer. Compare wall times and
check the individual samples for GPU timing availability.

For short render times, increase the work per render:

```sh
node test/renderPerformanceBenchmark.mjs --baseline HEAD --backend all --workload 10
```

`--workload` accepts integers from 1 to 16 and defaults to 1. For Mandelbrot,
Julia, custom formulas, and Orbit Trap, it scales the pixel count approximately
by that factor while preserving the aspect ratio and view. A GPU case whose timing
stays unclear is measured again automatically with 8 times the work (up to 16);
the report then shows the workload it used. For Buddhabrot and
Anti-Buddhabrot, it multiplies the sample count and keeps the resolution fixed.
Use `--max-iter N` to set the iteration limit independently. The
`mandelbrot-direct` case exercises the GPU path used at ordinary zoom levels,
and `mandelbrot` exercises the perturbation shader. Both revisions use identical
settings. The table shows the actual resolution, iteration limit and sample count.
The `orbit-period` and `orbit-period-labels` cases measure the time to produce the
colors, plus the period map for labels, including GPU readback when available. Compare CPU and GPU images
in [the Orbit Period browser test](test/orbitPeriodGpuBrowserTests.html).
To compare Sine and Mandelbrot at the same center, zoom, 800×600 resolution
and 1,000 iterations, use the following cases. The period cases include the
cost of starting any refinement Workers. Interactive renders can also reuse
Workers that are already running.

```sh
node test/renderPerformanceBenchmark.mjs --baseline-snapshot "$benchmark_dir/before" --backend native --cases period-size-mandelbrot,period-size-direct,period-size-sine,exponential-direct,orbit-period,sine-period,orbit-period-labels,custom-period-labels,cosine-period-labels,tangent-period-labels,exponential-period-labels
```

Use `sine-direct`, `sine-trap`, `sine-buddhabrot` and `sine-anti-buddhabrot` to
compare the same formula across the default workloads for those modes.
Increase `--timeout` if a backend needs more than 600 seconds.

The cases cover standard Mandelbrot, Julia, custom formulas, fixed and variable
rotation, Orbit Trap, Buddhabrot, and Anti-Buddhabrot. Each case uses matching
coordinates, resolution, iteration count, and, for Buddhabrot, a fixed sample
count and seed. The benchmark alternates run order, discards two warmup pairs,
and reports the median completion and GPU compute times over seven measured
pairs. Percentages are the median of the paired time ratios. GPU compute time
is reported when the adapter supports timestamps. CPU Buddhabrot uses one
browser Worker. Completion timings cover renderer output, and exclude canvas
compositing. Use `--json` for raw samples, first-render timings, case settings,
and browser information. Use `--list` to find the opt-in `formula-*` cases for
the special-function presets.

CPU rendering regressions: `node --test test/cpuRenderingTests.mjs test/customDeepZoomTests.mjs`.
Rebased deep zoom tables and trap summaries: `node --test test/rebasedPerturbationTests.mjs test/rebasedCubicTests.mjs`.
Very long iterations and very deep references: `node --test test/longIterationTests.mjs test/orbitCaptureTests.mjs`, and `test/test.html?suite=rebased-deep-zoom` with `&case=passage`, `&case=ordinary`, `&case=unending`, `&case=undecided`, `&case=center` or `&case=depth`.
Expanded operations, convergence formulas and paired-precision eligibility: `node --test test/deltaProgramTests.mjs`.
Open `test/test.html?suite=universal-formulas` to compare them, along with Orbit Period and TIA at ordinary zoom, with high-precision or CPU results.
Open `test/test.html?suite=rebased-deep-zoom` to compare the shared WebGPU kernel with fixed-point evaluation
for normal colors, Orbit Period and Orbit Trap; `&case=NAME` selects matching views. Boundary views allow at most the
change caused by shifting the direct calculation by 1/2000 pixel, plus 1% of the pixels.
The `gpu-resources` suite compares custom deep zooms against per-sample fixed-point evaluation, including Smooth, supersampling and composited RGBA pixels. `test/test.html?suite=gpu-resources&case=tia` checks TIA GPU/CPU exact RGBA, nonzero GPU work, conjugate row certification and its exclusions, history, Julia, custom palette choices, deep zoom, and cancellation.
Initial View domain and Fixed Samples regressions: `node test/buddhabrotSamplingTests.mjs`.
Open `test/test.html?suite=buddhabrot-adaptive-sampling` to verify on CPU Workers and
WebGPU that the derived disk recovers trajectories missed by the old fixed disk.
Complex formula and escape-rule regressions: `node --test test/complexIterationTests.mjs`.
Open `test/test.html?suite=complex-iteration` for CPU/WebGPU formula forms,
special-function approximations, escape classification, Orbit Trap and Buddhabrot checks. Custom formulas
use the selected escape radius with Smooth both OFF and ON; smoothing never
changes an escaped point into an interior point. Non-finite results and
components with magnitude at least `1e20` terminate the orbit as escaped.
Buddhabrot/Anti-Buddhabrot automatically align orbit hits with the ordinary
parameter-plane axes for formulas of the form `f(z) + a*c + b`: hits are displayed
at `(z-b)/a`. This aligns rotations, translations and scaling such as `c*i`,
`c+i` and `2*c`. Iteration and escape tests retain the original coordinates.
Julia and nonlinear, mixed or singular parameter terms retain raw orbit coordinates.
Run `node --test test/buddhabrotProjectionTests.mjs` for projection regressions.
With the local server running, open `test/test.html?suite=cpu-worker` for Worker batch,
bitmap-cache update, cancellation and subsequent-job checks.

Buddhabrot CPU checks: `node test/buddhabrotWorkerTests.mjs`,
`node test/buddhabrotRunnerTests.mjs`, `node test/buddhabrotConvergenceTests.mjs`,
`node test/buddhabrotRealtimeTests.mjs`, `node test/buddhabrotSettingsTests.mjs`
and `node test/buddhabrotContinuousTests.mjs`.
The worker tests accept `BUDDHA_REFERENCE_WORKER=/path/to/old-worker.mjs` to
compare seeded orbit hits, colors and immediate RGB density with an earlier implementation.
For seeded single-worker CPU timing use `node test/renderPerformanceBenchmark.mjs --backend cpu --cases buddhabrot,anti-buddhabrot,history-buddhabrot --rounds 3 --warmup 2`.
The shared benchmark compares isolated revisions with an explicit sample seed and
includes Worker completion.
For seeded WebGPU parity across the formula presets, run
`python3 test/buildBuddhabrotGpuParityReference.py` and open
`test/test.html?suite=buddhabrot-gpu-functions`. The reference is the first revision
that draws the current sample sequence, together with every module it imports.
Open `test/test.html?suite=buddhabrot-gpu-regressions` to check that finite renders
do not repeat full-image readbacks, that Continuous Stop keeps every contribution,
and that Fixed Samples keeps the orbits and palette at other zooms. Add
`&case=offset-stress` for the large sample-counter stress case, or `&case=all` for both.
Open `test/test.html?suite=buddhabrot-deep` to compare GPU-only deep views (up to about
`1e281`, plus zeta, history and Julia formulas) with the fixed-point Workers.
For seeded WebGPU timing and density comparison between revisions, use the
`buddhabrot`, `anti-buddhabrot`, `julia-buddhabrot` and `history-*` cases of the shared benchmark.
Immediate CPU sampling yields at sample checkpoints when its 8 ms time slice
expires; delayed rendering still advances each active trajectory once per Delay.

The browser test index groups the regression suites and links to the standalone
comparison pages and benchmarks. Select one suite to run it.

1. Start the local server:

```bash
node server.js
```

2. Open:

```text
http://localhost:3030/test/test.html
```

For `test/test.html?suite=settings-layout`, keep the test tab focused so the browser
emits the input focus events used to simulate the mobile keyboard. In headless
Chromium with CDP, use `Page.bringToFront` and `Emulation.setFocusEmulationEnabled`
with `enabled: true` before running the page.

## Performance Notes

- CPU mode scales with worker count and tile size.
- WebGPU can significantly improve throughput at deeper zoom levels, but smoothness may vary by device.
- BigInt operations are intentionally concentrated in high-precision reference calculations to keep hot loops fast.

## Attribution

This project is based on [bertbaron/mandelbrot](https://github.com/bertbaron/mandelbrot) by Bert Baron and includes substantial enhancements.

## License

GPL-3.0. See [LICENSE](LICENSE) for details.

GPU resource regression tests require a WebGPU-capable browser and the local server:

```text
http://localhost:3030/test/test.html?suite=gpu-resources
```

They cover buffer reuse, output stability after setting changes, odd image sizes,
readback buffer limits, mapping failure recovery, and repeated rendering. Shader
outputs are also compared with frozen pre-optimization generators, including
reference-limit ties, custom formulas using iteration numbers and orbit history,
smooth coloring, and supersampling.

Animation Prepare benchmark: open
`test/test.html?suite=animation-prepare-performance&repeats=3` with the local server.
It measures complete Prepare time (including image encoding and storage commit),
GPU readback bytes, pipeline/buffer creation and exact-reference calculation
counts for normal, deep-zoom, CPU Buddhabrot and GPU Buddhabrot frames. It also
hashes every decoded frame for comparison against a frozen baseline. Timing is
diagnostic, not a test pass threshold; use `?case=normal&repeats=3` to isolate one
case. Measurements are recorded in
`docs/benchmarks/animation-prepare-2026-10-26.json`.
