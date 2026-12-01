# Mathematical Foundations

## Gaussian convolution

For image intensity `I` and Gaussian kernel `Gσ`, smoothing is the discrete convolution `Iσ(x,y) = (Gσ * I)(x,y)`. The isotropic kernel is `Gσ(x,y) = (1/(2πσ²)) exp(-(x²+y²)/(2σ²))`. It reduces high-frequency noise while also softening boundaries; σ is therefore a consequential parameter.

## Otsu threshold

For candidate threshold `t`, partition the grayscale histogram into classes `C0` and `C1`. Otsu selects `t* = arg max_t [ω0(t)ω1(t)(μ0(t)-μ1(t))²]`, equivalently maximizing between-class variance. The method assumes a useful two-class histogram; uneven illumination or overlapping intensities can violate that assumption. Adaptive Gaussian thresholding instead compares each pixel with a local weighted neighborhood mean minus an offset.

## Morphology and connected components

Opening is erosion followed by dilation and removes small foreground protrusions; closing is dilation followed by erosion and fills small gaps. A structuring element determines the scale of these effects. Connected components assign an integer label to each connected foreground region under the chosen pixel connectivity.

## Distance transform and watershed

For foreground set `M`, the Euclidean distance transform is `D(p) = min_{q ∉ M} ||p-q||₂`. Local maxima of `D` seed markers near object interiors. Watershed on `-D`, constrained to `M`, grows marker basins until they meet and can separate touching objects. Results depend on marker spacing and the shape of the binary mask; watershed does not infer biological identity.

## Region measurements

- Area: `A = N` foreground pixels (`px²`); with scale `s` µm/px, `Aphysical = N s²`.
- Perimeter: boundary length estimated from the region contour (`px`); physical length is `P s`.
- Equivalent diameter: diameter of a circle with equal area, `d_eq = 2√(A/π)`.
- Aspect ratio: major axis length divided by minor axis length.
- Circularity: `C = 4πA/P²`; a continuous ideal circle has 1. Pixel perimeter estimators and rasterization affect the measured value.
- Solidity: region area divided by the area of its convex hull.
- Mean intensity: arithmetic mean of original grayscale pixel values in the region.
- Integrated intensity: `Σ I(p) = A × mean intensity` for the region.

Major/minor axes and centroid follow second-moment region measurements. Measurements describe the binary segmentation and source intensities; they do not establish cell identity or viability.
