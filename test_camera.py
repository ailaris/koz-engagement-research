import cv2
from inference import EngagementPredictor

predictor = EngagementPredictor()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Failed to open camera")

try:
    while True:
        ok, frame = cap.read()

        if not ok:
            break

        result = predictor.predict(frame)

        if result is not None:
            x, y, w, h = result["box"]

            cnn = result["cnn_vit"]
            fusion = result["fusion"]

            print(
                f"CNN+ViT: {cnn['label']} "
                f"({cnn['confidence']:.1%}) | "
                f"{cnn['latency_ms']:.2f} ms"
            )

            print(
                f"Fusion: {fusion['label']} "
                f"({fusion['confidence']:.1%}) | "
                f"{fusion['latency_ms']:.2f} ms"
            )

            print("-" * 40)

            cv2.rectangle(
                frame, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

        cv2.imshow("KOZ - Camera Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()