import cv2
import numpy as np
import math

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ROI
    roi = frame[100:400, 100:400]
    cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Skin color range
    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = np.ones((3,3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5,5), 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    gesture = "SHOW HAND"

    if contours:
        cnt = max(contours, key=cv2.contourArea)

        if cv2.contourArea(cnt) > 3000:

            hull = cv2.convexHull(cnt, returnPoints=False)

            if hull is not None and len(hull) > 3:
                defects = cv2.convexityDefects(cnt, hull)
                count_defects = 0

                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = cnt[s][0]
                        end = cnt[e][0]
                        far = cnt[f][0]

                        a = math.dist(start, end)
                        b = math.dist(start, far)
                        c = math.dist(end, far)

                        if b * c == 0:
                            continue

                        angle = math.acos(
                            (b*b + c*c - a*a) / (2*b*c)
                        ) * 57

                        if angle < 90 and d > 2000:
                            count_defects += 1
                            cv2.circle(roi, tuple(far), 5, (0,0,255), -1)

                        cv2.line(roi, tuple(start), tuple(end), (0,255,0), 2)

                if count_defects == 0:
                    gesture = "ONE"
                elif count_defects == 1:
                    gesture = "TWO"
                elif count_defects == 2:
                    gesture = "THREE"
                elif count_defects == 3:
                    gesture = "FOUR"
                elif count_defects >= 4:
                    gesture = "FIVE"

    cv2.putText(frame, gesture, (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 2,
                (0, 0, 255), 3)

    cv2.imshow("Mask", mask)
    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()