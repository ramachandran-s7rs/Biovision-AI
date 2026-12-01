# Phase 1 Algorithm Specification

1. Decode a supported raster file. Validate the image and retain its original pixel matrix; the display/processing view is scaled to uint8 independently.
2. Convert to grayscale for classical OpenCV processing. Optional Gaussian blur, median filtering, CLAHE, thresholding, and opening/closing can be chained.
3. Create a foreground mask using Otsu global threshold or adaptive Gaussian threshold, with selectable dark or bright foreground.
4. Apply opening/closing and discard connected components below the user-specified pixel area.
5. Optionally calculate the Euclidean distance transform, identify local-maximum markers, and run marker-controlled watershed on the negative distance surface.
6. Measure each nonzero label with region geometry. Use the original image matrix (not processed output) for mean and integrated intensity.
7. Visualize source, mask, and label overlay; export actual measurement rows and aggregate statistics.

Thresholding and cleanup can erase faint structures or join adjacent regions. Distance peaks can over-split textured/irregular regions or under-split close nuclei. Always check the displayed binary mask and overlay.
