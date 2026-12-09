import cv2
import numpy as np

def get_color_ratios(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    total_pixels = frame.shape[0] * frame.shape[1]

    # Red
    lower_red1 = np.array([0,120,70])
    upper_red1 = np.array([10,255,255])
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1)
    red_ratio = cv2.countNonZero(mask_red) / total_pixels

    # Yellow
    lower_yellow = np.array([20,100,100])
    upper_yellow = np.array([30,255,255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    yellow_ratio = cv2.countNonZero(mask_yellow) / total_pixels

    # Orange
    lower_orange = np.array([10,100,100])
    upper_orange = np.array([20,255,255])
    mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)
    orange_ratio = cv2.countNonZero(mask_orange) / total_pixels

    # Green
    lower_green = np.array([35,100,100])
    upper_green = np.array([85,255,255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = cv2.countNonZero(mask_green) / total_pixels

    return red_ratio, yellow_ratio, orange_ratio, green_ratio


def get_shape_features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return 0, 0

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    if perimeter == 0:
        circularity = 0
    else:
        circularity = (4 * np.pi * area) / (perimeter * perimeter)

    x,y,w,h = cv2.boundingRect(cnt)
    aspect_ratio = w / h

    return circularity, aspect_ratio


def classify(red, yellow, orange, green, circularity, aspect_ratio):


    if red > 0.2 and circularity > 0.7:
        return "Apple"


    elif green > 0.15 and 0.8 < aspect_ratio < 1.8:
        return "Mango"


    elif orange > 0.2 and circularity > 0.65:
        return "Orange"


    elif red > 0.15 and circularity > 0.6:
        return "Tomato"


    elif yellow > 0.15 and aspect_ratio > 1.5:
        return "Papaya"

    else:
        return "Unknown"

# 🎥 Open Camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.resize(frame, (400,400))

    red, yellow, orange, green = get_color_ratios(frame)
    circularity, aspect_ratio = get_shape_features(frame)

    fruit = classify(red, yellow, orange, green, circularity, aspect_ratio)

    cv2.putText(frame, fruit, (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.imshow("Fruit Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()