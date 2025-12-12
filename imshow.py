import cv2

# Read the image
img = cv2.imread('input.jpg')

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply thresholding for black and white
_, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Save the result
# cv2.imwrite('output_bw.jpg', bw)

# Show the result in a 640x480 window
cv2.namedWindow('Black and White', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Black and White', 640, 480)
cv2.imshow('Black and White', bw)
cv2.waitKey(0)
cv2.destroyAllWindows()