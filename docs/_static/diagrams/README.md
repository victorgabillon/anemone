# Editing the diagrams

These are hand-editable SVG sources, not generated build products. Each original
has a 640-unit desktop viewBox and a 300-unit `-mobile.svg` companion. The seven
concepts and their meanings are identical across compositions. Open a file in a
text editor and browser; no specialized graphics tool is required.

- Coordinates start at the upper-left; x grows right, y grows down. Rectangles
  supply x/y/width/height. Text x is the horizontal center and y is its baseline.
- `M x y L x y` draws an edge; the shared `arrow` marker supplies its head.
- Plum-neutral boxes denote positions; green denotes terminal rewards; blue highlights
  an active branch or an update. Labels carry meaning independently of color.
- Solid arrows denote forward search connections. Dashed arrows denote backward
  propagation. Preserve direction and all incoming paths at a transposition.
- CSS at each file's start defines the same palette. Keeping it inside each image
  makes downloads self-contained. Apply palette changes to both compositions.
- Mobile text is 16–17 canvas units, with short labels and stacked groups. Do not
  shrink the desktop canvas to fit. Test the narrowest 320px page separately.
- Preserve `title`, `desc`, page alt text and captions. The document's `picture`
  element chooses mobile at 600px and below. Explicit theme changes propagate
  through CSS `color-scheme`; standalone SVGs follow the system preference.

Example: move a box by changing its rect x/y, then its text x/y and connected
path endpoints. Keep edges behind boxes. Review changed arithmetic against the
public example or the scientific contract, not against a screenshot alone.
