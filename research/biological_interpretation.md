# Biological Interpretation and Limits

The output objects are image regions selected by a classical intensity-based algorithm. They are not automatically cells, nuclei, or biological units. Segmentation errors can change cell counts and bias shape and intensity statistics. Staining, focus, illumination, detector settings, compression, overlap, and the selected preprocessing all influence measurements.

Use calibration from the image acquisition metadata or a validated scale bar before interpreting physical dimensions. Mean and integrated intensity are in the pixel-value scale of the source image; they are not comparable across imaging sessions without an appropriate acquisition and normalization protocol. The application makes no diagnostic claims and does not replace expert review.

When publishing, record the image source, acquisition settings when available, preprocessing sequence, segmentation parameters, calibration, and exclusions. Validate parameter settings on representative, manually reviewed images before comparing biological groups.
