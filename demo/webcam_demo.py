import time
import cv2
import numpy as np
from demo.predict import predict

LABELS = ["Landfill", "Recycle", "Compost"]

def preprocess(crop):
    color = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) # convert to RGB
    resized = cv2.resize(color, (128, 128), interpolation=cv2.INTER_AREA) #crop to 128x128
    normalized = resized.astype(np.float32) / 255.0 # normalize to 0-1
    return normalized 


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev = time.perf_counter() # current time to measure FPS
    fps = 0

    history = [] # holds last 8 predictions for smoothing

    while True:
        now = time.perf_counter() # current time
        dt = now - prev # how long 1 frame took
        prev = now # update prev time 

        ok, frame = cap.read() 
        if not ok:
            break

        # center box
        h = frame.shape[0] # height
        w = frame.shape[1] # width
        size = 300 

        # top left
        x1 = (w - size) // 2  
        y1 = (h - size) // 2 
        
        # bottom right
        x2 = x1 + size 
        y2 = y1 + size

        # crop before drawing box to avoid drawing on the crop
        crop = frame[y1:y2, x1:x2]

        # predict
        probs = predict(preprocess(crop)) # get probabilities
        history.append(probs) # add to history
        if len(history) > 8:
            history.pop(0) # remove the oldest
        avg_probs = sum(history) / len(history) # average over history


        i = np.argmax(avg_probs) # get best class
        text = LABELS[i] + " " + str(round(avg_probs[i] * 100, 2)) + "%"

        # draw box, label, FPS
        fps = 1 / dt
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, "FPS: " + str(round(fps, 1)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Waste Classifier", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()