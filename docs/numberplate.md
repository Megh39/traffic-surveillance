
# **What we fixed and how our number plate localization works**

We have successfully improved the first component of our custom ANPR system: **number plate localization**.

Let's understand the complete process, including the problems we encountered, why they happened, what we changed, and how the final annotated image was generated.

## **1. Our original problem**

Initially, we used a basic contour-based approach.

The original algorithm followed this sequence:

**Original vehicle image**

**Grayscale conversion**

**Gaussian blur**

**Canny edge detection**

**Morphological closing**

**Contour extraction and filtering**

**Candidate number plate regions**

The problem was that the algorithm detected individual characters instead of the complete number plate.

For example, it identified `MH`, `20`, and `EJ` as separate regions.

It also detected the vehicle emblem because it had a plate-like rectangular shape.

**Why did this happen?**

Canny detects edges wherever there are significant changes in image intensity. These edges are not exclusive to number plates.

For example:

- Vehicle emblems have edges.
- Grilles have edges.
- Headlights have edges.
- Number plate characters have edges.

Consequently, simply extracting contours was insufficient to distinguish a number plate from other vehicle components.

## **2. First improvement: Increasing the morphological kernel**

We initially increased the horizontal morphological kernel from 9 pixels to approximately 67 pixels for your image.

The purpose was to connect nearby character edges into one larger region.

A morphological kernel is a small matrix used by an image-processing operation to determine how neighboring pixels interact.

However, this attempt did not produce the desired result. The complete number plate was still missed.

This taught us something important: increasing the kernel size alone does not guarantee that the correct region will be detected.

## **3. Second improvement: Black-hat filtering and horizontal gradients**

We changed our localization strategy.

Instead of relying exclusively on Canny edges, we introduced three important operations.

**A. Black-hat morphological filtering**

Black-hat filtering highlights dark regions against a relatively lighter background.

Our sample has dark registration characters on a white number plate.

This makes black-hat filtering useful because it emphasizes the character structures.

**B. Horizontal gradient detection using Sobel**

We then applied the Sobel operator.

The Sobel operator calculates changes in image intensity in a particular direction.

We used:

- `dx = 1`: Detect intensity changes along the horizontal direction.
- `dy = 0`: Do not calculate the vertical gradient.

This emphasizes vertical character strokes, because those strokes produce intensity changes as we move horizontally across them.

**C. Thresholding**

After calculating the gradient, we converted it into a binary image using Otsu's thresholding method.

A binary image contains two pixel values:

- White (255): Selected foreground pixels.
- Black (0): Background pixels.

This makes it easier to connect character responses and identify candidate regions.

Our improved pipeline became:

**Original image**

**Grayscale + Gaussian blur**

**Black-hat filtering**

**Sobel horizontal gradient**

**Otsu thresholding**

**Morphological closing and opening**

**Contour extraction and geometric filtering**

**Plate candidates**

This approach successfully produced a candidate covering the complete number plate.

## **4. Third improvement: Removing false positives**

Even after introducing black-hat filtering and Sobel gradients, we had multiple false detections.

The algorithm detected:

- The vehicle emblem.
- Large sections of the bonnet.
- Other rectangular regions.

We needed additional geometric filtering.

We introduced two conditions.

**A. Minimum relative width**

```
if width / image_width < self.min_width_ratio:    continue
```

Our current setting is:

`min_width_ratio = 0.12`

This rejects regions that are too narrow relative to the complete image.

**B. Maximum relative height**

```
if height / image_height > self.max_height_ratio:    continue
```

Our current setting is:

`max_height_ratio = 0.25`

This rejects unusually tall candidate regions.

**C. Validate after padding**

This was another important correction.

We initially evaluated the dimensions of the original contour. However, we subsequently added padding around the candidate region.

Padding means adding extra pixels around a detected region so that the complete number plate is not accidentally cropped.

We therefore added another filtering check after calculating the padded bounding box.

This was particularly effective for rejecting the large bonnet and grille regions.

The final result contains just one candidate for this particular image.

## **5. How is the final output generated?**

Let's understand the actual result produced by our program.

[ANPR: Automatic Number Plate (Licence plate)Recognition | by Paramteraiya | Medium](https://images.openai.com/static-rsc-4/wy4bguDsPv_tKrhcEEqZbf0iVMsJBjVvPWw12FN2RZjwPZolpXeOYLplS6KbiUc4C3rME9FYjXyNbfx6Rz_hluGQmkWwMtxIj1coJ4V95rTEq_1dlHSlX4sRR1OCR2eeqbLjmsXxEaj_lyr6EBFklH6ltBbp4GcFkZexI2Hgfcc?purpose=inline)

[paramteraiya.medium.com](https://paramteraiya.medium.com/anpr-automatic-number-plate-licence-plate-recognition-c6c15eda6931?utm_source=chatgpt.com)

## **Final localization result**

Image dimensions

**447 × 447**

Candidates detected

**1**

Bounding box

**(67, 266, 292, 55)**

Ranking score

**0.744**

The bounding box is represented by four values:

`(x, y, width, height)`

For our output:

| Parameter | Value | Meaning                      |
| --------- | ----- | ---------------------------- |
| x         | 67    | Horizontal starting position |
| y         | 266   | Vertical starting position   |
| width     | 292   | Bounding box width           |
| height    | 55    | Bounding box height          |

The bottom-right coordinate is calculated as:

\\[ (x+w,\ y+h) \\]

Therefore:

\\[ (67+292,\ 266+55)=(359,\ 321) \\]

The detected region extends from `(67, 266)` to `(359, 321)`.

It covers the complete number plate with some surrounding padding.

### **Where does the green rectangle come from?**

Our visualization utility performs these operations:

1. Reads the original image using `cv2.imread()`.
2. Passes the image to `PlateLocalizer.localize()`.
3. Receives a list of `PlateCandidate` objects.
4. Reads the bounding box of each candidate.
5. Uses `cv2.rectangle()` to draw a green rectangle.
6. Uses `cv2.putText()` to display its candidate number and score.
7. Uses `cv2.imwrite()` to save the annotated image.

The important distinction is that **the green rectangle is generated by our visualization script, not by the localization algorithm itself.**

The localization algorithm returns coordinates and scores. The visualization script uses those coordinates to draw the rectangle.

## **6. What do the score and edge density mean?**

Our final candidate has:

| Measurement   | Value |
| ------------- | ----- |
| Aspect ratio  | 5.31  |
| Edge density  | 0.534 |
| Ranking score | 0.744 |

**Aspect ratio:** Width divided by height. It describes the shape of the candidate.

**Edge density:** The proportion of pixels classified as foreground in the candidate's binary region. Here, approximately 53.4% of the original candidate region's pixels are foreground.

**Ranking score:** A manually designed score combining aspect ratio suitability and edge density.

The score of 0.744 is not a 74.4% probability that this region contains a number plate. It is only a heuristic ranking score.

## **7. What have we actually completed?**

First component working on the test image

| Component                  | Status      |
| -------------------------- | ----------- |
| Full-image processing      | Implemented |
| Grayscale conversion       | Implemented |
| Noise reduction            | Implemented |
| Black-hat filtering        | Implemented |
| Sobel gradient detection   | Implemented |
| Thresholding               | Implemented |
| Morphological operations   | Implemented |
| Contour extraction         | Implemented |
| Geometric filtering        | Implemented |
| Candidate ranking          | Implemented |
| Duplicate suppression      | Implemented |
| Bounding-box visualization | Implemented |

One qualification: we have demonstrated successful localization on one sample image. We have not yet established localization accuracy across a dataset, motorcycle plates, two-line plates, night images or distant vehicles.

## **8. What happens next?**

Now we move to the second major component: **Number Plate Extraction and Character Segmentation**.

The distinction is important:

- Localization finds where the number plate is.
- Extraction crops the detected plate out of the original image.
- Segmentation separates individual characters inside that crop.
- Recognition identifies which character each segment represents.

Our next task is to take the detected bounding box and extract the actual plate image.

For this example, the expected text is `MH20EJ0364`, but we will not hardcode that text anywhere. The recognition system must determine it from the image.

We should also test localization on several different images before treating this component as complete.
