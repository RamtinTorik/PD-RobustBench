
<!-- Table 1 -->
**Table 1.** Dataset and split characteristics. *Subjects shared* is the number of participant groups that occur in both the released training and test partitions; for PDRAW every test subject also occurs in training, which is why PDRAW is evaluated with subject-wise cross-validation.

| Configuration | Train images | Train subjects | Test images | Test subjects | Subjects shared |
|---|---|---|---|---|---|
| HandPD-meander | 260 | 65 | 108 | 27 | 0 |
| HandPD-spiral | 260 | 65 | 108 | 27 | 0 |
| PDRAW-spiral | 72 | 28 | 30 | 25 | 25 |
| PDRAW-wave | 72 | 28 | 30 | 24 | 24 |


<!-- Table 2 -->
**Table 2.** The 18 corruption families with monotonic severities, explicit units, and the distortion actually produced on the test images (mean PSNR per severity, SSIM at severity 5, and the relative change in total ink mass from severity 1 to severity 5). PSNR decreases monotonically with severity for every family, which is asserted by the analysis code. Ink mass is the number of pixels darker than a reference threshold, the Otsu threshold of the clean image, so under the stroke families the column measures morphological ink removal or addition directly; under underexposure and shadow, global darkening pushes background paper pixels below that threshold and the column reports a large apparent increase (+410.4% and +288.2%) that reflects the threshold, not new ink.

| Family | Kind | Severity 1 to 5 | Unit | PSNR L1 to L5 (dB) | SSIM L5 | Ink change L1 to L5 (%) |
|---|---|---|---|---|---|---|
| jpeg | photometric | 90, 70, 50, 30, 10 | JPEG quality factor | 37.6 / 33.6 / 32.0 / 30.6 / 27.3 | 0.778 | +0.2 to -0.5 |
| gaussian blur | photometric | 0.5, 1.0, 1.5, 2.0, 2.5 | Gaussian sigma (px) | 37.4 / 27.8 / 24.8 / 23.1 / 22.1 | 0.678 | -0.0 to -0.0 |
| gaussian noise | photometric | 4.0, 8.0, 12.0, 16.0, 20.0 | sigma (grey levels, 0-255) | 36.1 / 30.4 / 27.2 / 25.0 / 23.3 | 0.426 | +1.9 to +9.6 |
| impulse noise | photometric | 0.002, 0.005, 0.01, 0.02, 0.05 | corrupted-pixel fraction | 30.8 / 26.6 / 23.8 / 20.8 / 16.7 | 0.430 | +0.7 to +18.1 |
| speckle noise | photometric | 0.02, 0.05, 0.08, 0.12, 0.16 | multiplicative sigma | 35.0 / 27.6 / 24.1 / 21.1 / 19.0 | 0.290 | +2.1 to +28.3 |
| contrast reduction | photometric | 0.85, 0.7, 0.55, 0.4, 0.25 | contrast factor | 34.7 / 28.8 / 25.3 / 22.8 / 20.9 | 0.770 | +1.8 to +1.8 |
| underexposure | photometric | 0.9, 0.8, 0.7, 0.6, 0.5 | brightness factor | 20.8 / 14.8 / 11.3 / 8.8 / 6.9 | 0.727 | +83.6 to +410.4 |
| shadow | photometric | 0.85, 0.7, 0.55, 0.42, 0.3 | brightness at the darkest corner | 22.5 / 16.6 / 13.1 / 10.9 / 9.3 | 0.840 | +63.2 to +288.2 |
| perspective | geometric | 0.02, 0.04, 0.06, 0.08, 0.1 | corner displacement (fraction of min(h,w)) | 19.4 / 17.1 / 16.5 / 16.2 / 16.1 | 0.412 | -1.3 to -6.4 |
| rotation | geometric | 5, 10, 15, 20, 25 | rotation angle (deg, counter-clockwise) | 20.8 / 18.7 / 17.8 / 17.3 / 17.1 | 0.492 | +0.0 to -0.4 |
| shear | geometric | 3, 6, 9, 12, 15 | shear angle (deg, horizontal) | 19.1 / 17.2 / 16.5 / 16.2 / 16.0 | 0.415 | +0.0 to -0.2 |
| zoom crop | geometric | 1.05, 1.1, 1.15, 1.2, 1.25 | linear zoom factor | 16.2 / 15.6 / 15.5 / 15.4 / 15.4 | 0.364 | +2.9 to +2.4 |
| stroke thinning | stroke | 1, 2, 3, 4, 5 | morphological erosion iterations | 21.6 / 18.2 / 17.3 / 17.0 / 16.9 | 0.572 | -34.9 to -67.0 |
| stroke thickening | stroke | 1, 2, 3, 4, 5 | morphological dilation iterations | 21.3 / 16.7 / 14.4 / 12.9 / 11.8 | 0.441 | +37.9 to +146.8 |
| broken strokes | stroke | 0.01, 0.02, 0.035, 0.06, 0.1 | fraction of ink pixels erased | 41.1 / 39.2 / 36.3 / 33.8 / 31.6 | 0.987 | -0.2 to -1.9 |
| binarization shift | stroke | 8, 16, 24, 32, 40 | Otsu threshold offset (grey levels) | 35.8 / 32.1 / 29.7 / 27.8 / 26.3 | 0.944 | -1.1 to -7.2 |
| low resolution | photometric | 128, 96, 64, 48, 32 | intermediate resolution (px) | 30.3 / 27.3 / 24.1 / 22.6 / 21.0 | 0.598 | +0.0 to +0.2 |
| paper texture | photometric | 0.03, 0.06, 0.1, 0.15, 0.2 | texture amplitude | 41.9 / 36.2 / 31.9 / 28.6 / 26.3 | 0.962 | +1.9 to +6.7 |


<!-- Table 3 -->
**Table 3.** Clean test performance (positive class = PD; decision threshold selected on the subject-grouped validation split). Intervals are 95% percentile intervals from a subject-level cluster bootstrap with 2000 resamples. *Clusters (participants)* is the number of resampling units, not the number of participants: PDRAW has 28 participants but its filenames yield 16 participant codes, and the code is the resampling unit (Section 3.5), so PDRAW intervals are conservative.

| Configuration | Model | Balanced accuracy [95% CI] | ROC-AUC | Images | Clusters (participants) |
|---|---|---|---|---|---|
| PDRAW-spiral | ResNet50 | 0.765 [0.622, 0.874] | 0.873 | 102 | 16 |
| PDRAW-spiral | VGG16 | 0.490 [0.280, 0.720] | 0.729 | 102 | 16 |
| PDRAW-spiral | EfficientNet-B0 | 0.569 [0.396, 0.760] | 0.767 | 102 | 16 |
| PDRAW-spiral | MobileNetV3-Large | 0.706 [0.557, 0.845] | 0.865 | 102 | 16 |
| PDRAW-wave | ResNet50 | 0.755 [0.538, 0.911] | 0.901 | 102 | 16 |
| PDRAW-wave | VGG16 | 0.735 [0.590, 0.862] | 0.765 | 102 | 16 |
| PDRAW-wave | EfficientNet-B0 | 0.794 [0.652, 0.910] | 0.896 | 102 | 16 |
| PDRAW-wave | MobileNetV3-Large | 0.686 [0.491, 0.865] | 0.912 | 102 | 16 |
| HandPD-spiral | ResNet50 | 0.912 [0.838, 0.967] | 0.974 | 108 | 27 |
| HandPD-spiral | VGG16 | 0.843 [0.690, 0.967] | 0.934 | 108 | 27 |
| HandPD-spiral | EfficientNet-B0 | 0.886 [0.793, 0.958] | 0.981 | 108 | 27 |
| HandPD-spiral | MobileNetV3-Large | 0.843 [0.673, 0.966] | 0.922 | 108 | 27 |
| HandPD-meander | ResNet50 | 0.815 [0.578, 0.960] | 0.891 | 108 | 27 |
| HandPD-meander | VGG16 | 0.826 [0.589, 0.971] | 0.874 | 108 | 27 |
| HandPD-meander | EfficientNet-B0 | 0.803 [0.571, 0.948] | 0.832 | 108 | 27 |
| HandPD-meander | MobileNetV3-Large | 0.809 [0.578, 0.957] | 0.825 | 108 | 27 |


<!-- Table 4 -->
**Table 4.** Variability over three training seeds (42/43/44) for HandPD, scored on the 40 corrupted conditions that all three seeds share (8 families at all five severities: jpeg, gaussian blur, gaussian noise, contrast reduction, underexposure, shadow, perspective, rotation) so that the spread reflects the seed and not the size of the corruption suite; the remaining families were benchmarked at the canonical seed only. PDRAW is not included because its variability is captured by the five cross-validation folds.

| Configuration | Model | PRS-P (mean ± SD) | Clean balanced accuracy (mean ± SD) |
|---|---|---|---|
| HandPD-spiral | ResNet50 | 76.7 ± 0.8 | 0.900 ± 0.010 |
| HandPD-spiral | VGG16 | 76.2 ± 0.9 | 0.822 ± 0.018 |
| HandPD-spiral | EfficientNet-B0 | 74.9 ± 1.9 | 0.897 ± 0.015 |
| HandPD-spiral | MobileNetV3-Large | 79.8 ± 3.1 | 0.861 ± 0.032 |
| HandPD-meander | ResNet50 | 77.4 ± 0.4 | 0.798 ± 0.012 |
| HandPD-meander | VGG16 | 76.4 ± 3.2 | 0.816 ± 0.021 |
| HandPD-meander | EfficientNet-B0 | 68.0 ± 1.3 | 0.837 ± 0.037 |
| HandPD-meander | MobileNetV3-Large | 72.5 ± 3.3 | 0.794 ± 0.010 |


<!-- Table 5 -->
**Table 5.** Balanced accuracy retained under each corruption family, averaged over severity levels and over the 16 model-configuration combinations at the canonical seed, with the same retention computed from threshold-free ROC-AUC. *Worst model* is the lowest value any single model reached.

| Family | Kind | Mean retention | AUC retention | Mean BalAcc | Worst model |
|---|---|---|---|---|---|
| stroke thinning | stroke | 0.761 | 0.770 | 0.573 | 0.548 |
| low resolution | photometric | 0.787 | 0.884 | 0.592 | 0.582 |
| stroke thickening | stroke | 0.819 | 0.867 | 0.617 | 0.579 |
| jpeg | photometric | 0.856 | 0.955 | 0.647 | 0.645 |
| rotation | geometric | 0.868 | 0.968 | 0.657 | 0.665 |
| gaussian blur | photometric | 0.872 | 0.941 | 0.660 | 0.660 |
| impulse noise | photometric | 0.887 | 0.953 | 0.672 | 0.563 |
| speckle noise | photometric | 0.892 | 0.951 | 0.676 | 0.735 |
| gaussian noise | photometric | 0.913 | 0.969 | 0.693 | 0.793 |
| zoom crop | geometric | 0.923 | 0.982 | 0.697 | 0.730 |
| binarization shift | stroke | 0.923 | 0.983 | 0.702 | 0.801 |
| perspective | geometric | 0.926 | 0.985 | 0.703 | 0.682 |
| shear | geometric | 0.930 | 0.991 | 0.706 | 0.697 |
| paper texture | photometric | 0.956 | 0.972 | 0.730 | 0.841 |
| shadow | photometric | 0.966 | 0.986 | 0.737 | 0.780 |
| broken strokes | stroke | 0.970 | 0.996 | 0.739 | 0.830 |
| contrast reduction | photometric | 0.972 | 1.003 | 0.741 | 0.741 |
| underexposure | photometric | 0.983 | 0.999 | 0.751 | 0.835 |


<!-- Table 6 -->
**Table 6.** Predictive robustness: PRS-P (100 × mean balanced accuracy over the 90 corrupted conditions, 95% subject-level bootstrap interval), the same mean under threshold-free ROC-AUC, explanation stability (ES) and the optional composite PRS-C. *Rank (by PRS-P)* orders the four models within a configuration; Table 12 ranks by PRS-C.

| Configuration | Model | Clean BalAcc | PRS-P [95% CI] | Corrupted ROC-AUC | ES (aligned ρ) | PRS-C | Rank (by PRS-P) |
|---|---|---|---|---|---|---|---|
| PDRAW-spiral | ResNet50 | 0.765 | 69.3 [56.7, 79.7] | 0.799 | 0.706 | 69.8 | 1 |
| PDRAW-spiral | VGG16 | 0.490 | 49.7 [30.7, 69.7] | 0.739 | 0.617 | 52.6 | 4 |
| PDRAW-spiral | EfficientNet-B0 | 0.569 | 58.6 [45.9, 71.1] | 0.729 | 0.694 | 62.1 | 3 |
| PDRAW-spiral | MobileNetV3-Large | 0.706 | 63.3 [49.8, 75.4] | 0.829 | 0.654 | 64.5 | 2 |
| PDRAW-wave | ResNet50 | 0.755 | 67.3 [50.9, 81.2] | 0.841 | 0.633 | 68.5 | 2 |
| PDRAW-wave | VGG16 | 0.735 | 67.0 [57.0, 76.4] | 0.721 | 0.631 | 66.6 | 3 |
| PDRAW-wave | EfficientNet-B0 | 0.794 | 72.4 [60.5, 82.5] | 0.852 | 0.720 | 72.3 | 1 |
| PDRAW-wave | MobileNetV3-Large | 0.686 | 63.3 [49.1, 75.8] | 0.843 | 0.702 | 66.3 | 4 |
| HandPD-spiral | ResNet50 | 0.912 | 70.9 [65.4, 76.4] | 0.892 | 0.697 | 72.9 | 4 |
| HandPD-spiral | VGG16 | 0.843 | 73.9 [64.2, 82.2] | 0.887 | 0.621 | 70.7 | 2 |
| HandPD-spiral | EfficientNet-B0 | 0.886 | 71.8 [66.6, 76.5] | 0.908 | 0.567 | 67.2 | 3 |
| HandPD-spiral | MobileNetV3-Large | 0.843 | 77.0 [64.1, 86.9] | 0.884 | 0.733 | 77.8 | 1 |
| HandPD-meander | ResNet50 | 0.815 | 75.4 [58.4, 87.0] | 0.860 | 0.521 | 73.6 | 2 |
| HandPD-meander | VGG16 | 0.826 | 75.8 [55.8, 88.7] | 0.846 | 0.745 | 77.1 | 1 |
| HandPD-meander | EfficientNet-B0 | 0.803 | 68.4 [54.1, 78.0] | 0.819 | 0.636 | 65.7 | 3 |
| HandPD-meander | MobileNetV3-Large | 0.809 | 68.4 [52.0, 79.6] | 0.819 | 0.775 | 69.1 | 3 |


<!-- Table 7 -->
**Table 7.** Grad-CAM stability per corruption family, plus the two single-level probes, which are listed for completeness and are not part of any score: mean Spearman correlation between the clean map and the corrupted map, computed after warping the corrupted map back into the clean reference frame (aligned) and, for comparison, in the corrupted frame (unaligned). Averaged over models and images.

| Family | Kind | Aligned ρ | Unaligned ρ | SSIM | IoU@20% |
|---|---|---|---|---|---|
| horizontal mirror (probe) | probe | 0.303 | 0.303 | 0.527 | 0.261 |
| stroke thinning | stroke | 0.350 | 0.350 | 0.421 | 0.276 |
| reverse rotation (probe) | probe | 0.444 | 0.369 | 0.482 | 0.319 |
| stroke thickening | stroke | 0.464 | 0.464 | 0.490 | 0.333 |
| low resolution | photometric | 0.473 | 0.473 | 0.495 | 0.360 |
| rotation | geometric | 0.532 | 0.504 | 0.539 | 0.386 |
| zoom crop | geometric | 0.534 | 0.522 | 0.517 | 0.385 |
| impulse noise | photometric | 0.567 | 0.567 | 0.583 | 0.430 |
| gaussian blur | photometric | 0.630 | 0.630 | 0.624 | 0.473 |
| jpeg | photometric | 0.644 | 0.644 | 0.621 | 0.482 |
| speckle noise | photometric | 0.669 | 0.669 | 0.640 | 0.497 |
| shear | geometric | 0.675 | 0.664 | 0.659 | 0.491 |
| perspective | geometric | 0.688 | 0.690 | 0.671 | 0.497 |
| gaussian noise | photometric | 0.721 | 0.721 | 0.687 | 0.541 |
| shadow | photometric | 0.787 | 0.787 | 0.760 | 0.611 |
| underexposure | photometric | 0.818 | 0.818 | 0.787 | 0.651 |
| contrast reduction | photometric | 0.821 | 0.821 | 0.797 | 0.676 |
| paper texture | photometric | 0.833 | 0.833 | 0.805 | 0.687 |
| binarization shift | stroke | 0.878 | 0.878 | 0.852 | 0.793 |
| broken strokes | stroke | 0.900 | 0.900 | 0.884 | 0.769 |


<!-- Table 8 -->
**Table 8.** Where the evidence sits (clean Grad-CAM). Region masses are fractions of the normalised map falling in the inner, middle and outer part of the drawing. *Thickness bias* is the CAM-weighted mean stroke half-width minus the unweighted mean (positive = the model prefers thicker strokes). *ρ vs randomised* is the sanity check against a re-initialised head. The last two columns are the faithfulness deletion test.

| Configuration | Model | Inner turn | Middle | Outer turn | Thickness bias | ρ vs randomised | Drop (top 10%) | Drop (random 10%) |
|---|---|---|---|---|---|---|---|---|
| PDRAW-spiral | ResNet50 | 0.019 | 0.038 | 0.017 | 0.004 | -0.068 | -0.120 | 0.004 |
| PDRAW-spiral | VGG16 | 0.010 | 0.013 | 0.015 | 0.005 | -0.071 | 0.003 | 0.020 |
| PDRAW-spiral | EfficientNet-B0 | 0.011 | 0.022 | 0.027 | 0.009 | -0.174 | -0.085 | 0.081 |
| PDRAW-spiral | MobileNetV3-Large | 0.011 | 0.034 | 0.036 | 0.002 | -0.218 | 0.074 | -0.029 |
| PDRAW-wave | ResNet50 | 0.029 | 0.029 | 0.009 | -0.008 | -0.078 | -0.057 | 0.047 |
| PDRAW-wave | VGG16 | 0.011 | 0.024 | 0.017 | 0.029 | -0.141 | 0.043 | 0.021 |
| PDRAW-wave | EfficientNet-B0 | 0.009 | 0.026 | 0.014 | 0.024 | -0.269 | -0.010 | 0.052 |
| PDRAW-wave | MobileNetV3-Large | 0.013 | 0.036 | 0.014 | 0.029 | 0.056 | 0.142 | 0.005 |
| HandPD-spiral | ResNet50 | 0.011 | 0.045 | 0.026 | 0.016 | -0.022 | -0.055 | -0.187 |
| HandPD-spiral | VGG16 | 0.015 | 0.020 | 0.062 | 0.028 | 0.023 | 0.137 | 0.114 |
| HandPD-spiral | EfficientNet-B0 | 0.008 | 0.043 | 0.074 | 0.005 | 0.151 | -0.147 | -0.441 |
| HandPD-spiral | MobileNetV3-Large | 0.007 | 0.030 | 0.046 | -0.023 | -0.223 | 0.088 | -0.113 |
| HandPD-meander | ResNet50 | 0.037 | 0.058 | 0.014 | 0.002 | 0.061 | 0.051 | -0.041 |
| HandPD-meander | VGG16 | 0.052 | 0.047 | 0.006 | -0.010 | 0.201 | 0.205 | 0.539 |
| HandPD-meander | EfficientNet-B0 | 0.023 | 0.091 | 0.009 | 0.002 | 0.030 | 0.191 | 0.011 |
| HandPD-meander | MobileNetV3-Large | 0.067 | 0.031 | 0.005 | -0.024 | 0.470 | -0.141 | -0.117 |


<!-- Table 9 -->
**Table 9.** Augmentation control: balanced accuracy under the geometric and photometric families for models trained without (base) and with (augmented) geometric and photometric augmentation, at the canonical seed. *Change* is in percentage points of balanced accuracy; the geometric families are rotation, shear and perspective, the photometric ones JPEG and Gaussian blur.

| Configuration | Model | Family | Base | Augmented | Change (pp) |
|---|---|---|---|---|---|
| HandPD-spiral | EfficientNet-B0 | rotation | 0.748 | 0.805 | +5.8 |
| HandPD-spiral | EfficientNet-B0 | shear | 0.764 | 0.784 | +2.0 |
| HandPD-spiral | EfficientNet-B0 | perspective | 0.752 | 0.762 | +1.1 |
| HandPD-spiral | EfficientNet-B0 | jpeg | 0.573 | 0.718 | +14.5 |
| HandPD-spiral | EfficientNet-B0 | gaussian blur | 0.586 | 0.753 | +16.6 |
| HandPD-spiral | MobileNetV3-Large | rotation | 0.800 | 0.853 | +5.3 |
| HandPD-spiral | MobileNetV3-Large | shear | 0.809 | 0.865 | +5.5 |
| HandPD-spiral | MobileNetV3-Large | perspective | 0.795 | 0.809 | +1.4 |
| HandPD-spiral | MobileNetV3-Large | jpeg | 0.787 | 0.779 | -0.8 |
| HandPD-spiral | MobileNetV3-Large | gaussian blur | 0.745 | 0.752 | +0.7 |
| HandPD-spiral | ResNet50 | rotation | 0.679 | 0.644 | -3.5 |
| HandPD-spiral | ResNet50 | shear | 0.715 | 0.647 | -6.8 |
| HandPD-spiral | ResNet50 | perspective | 0.776 | 0.710 | -6.6 |
| HandPD-spiral | ResNet50 | jpeg | 0.725 | 0.617 | -10.8 |
| HandPD-spiral | ResNet50 | gaussian blur | 0.795 | 0.734 | -6.1 |
| PDRAW-spiral | EfficientNet-B0 | rotation | 0.524 | 0.500 | -2.4 |
| PDRAW-spiral | EfficientNet-B0 | shear | 0.605 | 0.500 | -10.5 |
| PDRAW-spiral | EfficientNet-B0 | perspective | 0.519 | 0.500 | -1.9 |
| PDRAW-spiral | EfficientNet-B0 | jpeg | 0.505 | 0.500 | -0.5 |
| PDRAW-spiral | EfficientNet-B0 | gaussian blur | 0.519 | 0.500 | -1.9 |
| PDRAW-spiral | MobileNetV3-Large | rotation | 0.713 | 0.760 | +4.8 |
| PDRAW-spiral | MobileNetV3-Large | shear | 0.805 | 0.786 | -1.9 |
| PDRAW-spiral | MobileNetV3-Large | perspective | 0.743 | 0.752 | +0.9 |
| PDRAW-spiral | MobileNetV3-Large | jpeg | 0.571 | 0.738 | +16.7 |
| PDRAW-spiral | MobileNetV3-Large | gaussian blur | 0.586 | 0.657 | +7.1 |
| PDRAW-spiral | ResNet50 | rotation | 0.871 | 0.882 | +1.1 |
| PDRAW-spiral | ResNet50 | shear | 0.852 | 0.860 | +0.8 |
| PDRAW-spiral | ResNet50 | perspective | 0.770 | 0.832 | +6.2 |
| PDRAW-spiral | ResNet50 | jpeg | 0.681 | 0.840 | +15.9 |
| PDRAW-spiral | ResNet50 | gaussian blur | 0.694 | 0.773 | +7.9 |


<!-- Table 10 -->
**Table 10.** Invariance probes (not part of any score): a horizontal mirror, and the opposite rotation direction at the strongest severity. Values are the change in balanced accuracy relative to the clean condition.

| Probe | Mean change in BalAcc | Min | Max | n |
|---|---|---|---|---|
| mirror | -0.002 | -0.080 | 0.039 | 16 |
| rotation_neg | -0.143 | -0.264 | -0.020 | 16 |


<!-- Table 11 -->
**Table 11.** Paired subject-level bootstrap comparisons of PRS-P. Differences are in PRS-P points; the intervals are unadjusted percentile intervals, whereas the p-values are Holm-corrected across the six pairwise comparisons within each configuration. A difference whose interval excludes zero can therefore still have an adjusted p above 0.05, and it is the adjusted p that decides significance here.

| Configuration | Model A | Model B | PRS-P difference A-B [95% CI] | p (Holm) |
|---|---|---|---|---|
| PDRAW-spiral | EfficientNet-B0 | MobileNetV3-Large | -4.7 [-8.7, +0.1] | 0.162 |
| PDRAW-spiral | EfficientNet-B0 | ResNet50 | -10.8 [-19.4, -2.1] | 0.084 |
| PDRAW-spiral | EfficientNet-B0 | VGG16 | +9.0 [-3.0, +20.3] | 0.196 |
| PDRAW-spiral | MobileNetV3-Large | ResNet50 | -6.1 [-12.9, +0.9] | 0.196 |
| PDRAW-spiral | MobileNetV3-Large | VGG16 | +13.7 [+1.7, +25.5] | 0.088 |
| PDRAW-spiral | ResNet50 | VGG16 | +19.8 [+2.7, +35.8] | 0.084 |
| PDRAW-wave | EfficientNet-B0 | MobileNetV3-Large | +9.2 [+2.4, +16.2] | 0.060 |
| PDRAW-wave | EfficientNet-B0 | ResNet50 | +5.0 [-8.3, +18.8] | 1.000 |
| PDRAW-wave | EfficientNet-B0 | VGG16 | +5.5 [-1.7, +11.6] | 0.690 |
| PDRAW-wave | MobileNetV3-Large | ResNet50 | -4.1 [-16.9, +11.6] | 1.000 |
| PDRAW-wave | MobileNetV3-Large | VGG16 | -3.7 [-10.3, +2.1] | 0.840 |
| PDRAW-wave | ResNet50 | VGG16 | +0.5 [-15.1, +14.3] | 1.000 |
| HandPD-spiral | EfficientNet-B0 | MobileNetV3-Large | -5.2 [-12.2, +4.5] | 0.984 |
| HandPD-spiral | EfficientNet-B0 | ResNet50 | +1.0 [-3.7, +6.6] | 0.984 |
| HandPD-spiral | EfficientNet-B0 | VGG16 | -2.1 [-7.8, +4.7] | 0.984 |
| HandPD-spiral | MobileNetV3-Large | ResNet50 | +6.2 [-4.0, +13.7] | 0.880 |
| HandPD-spiral | MobileNetV3-Large | VGG16 | +3.1 [-0.7, +6.1] | 0.660 |
| HandPD-spiral | ResNet50 | VGG16 | -3.1 [-8.6, +3.5] | 0.984 |
| HandPD-meander | EfficientNet-B0 | MobileNetV3-Large | +0.0 [-2.7, +2.8] | 1.000 |
| HandPD-meander | EfficientNet-B0 | ResNet50 | -6.9 [-10.4, -3.2] | 0.010 |
| HandPD-meander | EfficientNet-B0 | VGG16 | -7.3 [-11.9, -1.2] | 0.078 |
| HandPD-meander | MobileNetV3-Large | ResNet50 | -6.9 [-9.9, -3.7] | <0.001 |
| HandPD-meander | MobileNetV3-Large | VGG16 | -7.3 [-11.8, -2.5] | 0.016 |
| HandPD-meander | ResNet50 | VGG16 | -0.4 [-4.5, +4.1] | 1.000 |


<!-- Table 12 -->
**Table 12.** Rank stability of the composite score under 2000 Dirichlet(1,1,1) weight draws. *P(rank 1)* is the fraction of draws in which the model attains the first rank; *Kendall τ* is the rank correlation between the reference-weight ordering and each draw, summarised over the 2000 draws by its mean and its 5th and 95th percentiles.

| Configuration | Model | PRS-C (reference weights) | Rank | P(rank 1) | Mean rank | 5th pct | 95th pct | Kendall τ [5th, 95th pct] |
|---|---|---|---|---|---|---|---|---|
| PDRAW-spiral | ResNet50 | 69.8 | 1 | 1.000 | 1.000 | 1 | 1 | 0.91 [0.67, 1.00] |
| PDRAW-spiral | VGG16 | 52.6 | 4 | 0.000 | 4.000 | 4 | 4 | 0.91 [0.67, 1.00] |
| PDRAW-spiral | EfficientNet-B0 | 62.1 | 3 | 0.000 | 2.730 | 2 | 3 | 0.91 [0.67, 1.00] |
| PDRAW-spiral | MobileNetV3-Large | 64.5 | 2 | 0.000 | 2.270 | 2 | 3 | 0.91 [0.67, 1.00] |
| PDRAW-wave | ResNet50 | 68.5 | 2 | 0.000 | 2.400 | 2 | 3 | 0.76 [0.67, 1.00] |
| PDRAW-wave | VGG16 | 66.6 | 3 | 0.000 | 3.690 | 3 | 4 | 0.76 [0.67, 1.00] |
| PDRAW-wave | EfficientNet-B0 | 72.3 | 1 | 1.000 | 1.000 | 1 | 1 | 0.76 [0.67, 1.00] |
| PDRAW-wave | MobileNetV3-Large | 66.3 | 4 | 0.000 | 2.910 | 2 | 4 | 0.76 [0.67, 1.00] |
| HandPD-spiral | ResNet50 | 72.9 | 2 | 0.000 | 2.080 | 2 | 3 | 0.97 [0.67, 1.00] |
| HandPD-spiral | VGG16 | 70.7 | 3 | 0.000 | 2.920 | 2 | 3 | 0.97 [0.67, 1.00] |
| HandPD-spiral | EfficientNet-B0 | 67.2 | 4 | 0.000 | 3.990 | 4 | 4 | 0.97 [0.67, 1.00] |
| HandPD-spiral | MobileNetV3-Large | 77.8 | 1 | 1.000 | 1.000 | 1 | 1 | 0.97 [0.67, 1.00] |
| HandPD-meander | ResNet50 | 73.6 | 2 | 0.145 | 2.520 | 1 | 4 | 0.71 [0.33, 1.00] |
| HandPD-meander | VGG16 | 77.1 | 1 | 0.805 | 1.190 | 1 | 2 | 0.71 [0.33, 1.00] |
| HandPD-meander | EfficientNet-B0 | 65.7 | 4 | 0.000 | 3.780 | 3 | 4 | 0.71 [0.33, 1.00] |
| HandPD-meander | MobileNetV3-Large | 69.1 | 3 | 0.050 | 2.500 | 2 | 3 | 0.71 [0.33, 1.00] |
