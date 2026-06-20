import cv2
import numpy as np


def initialize_features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    feature_params = dict(
        maxCorners=100,
        qualityLevel=0.3,
        minDistance=7,
        blockSize=7
    )

    points = cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)
    return gray, points


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("カメラを開けませんでした。")
        return

    ret, old_frame = cap.read()

    if not ret:
        print("最初のフレームを取得できませんでした。")
        cap.release()
        return

    old_gray, old_points = initialize_features(old_frame)
    mask = np.zeros_like(old_frame)

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            10,
            0.03
        )
    )

    print("q: 終了")
    print("r: 特徴点をリセット")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("フレームを取得できませんでした。")
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if old_points is not None:
            new_points, status, error = cv2.calcOpticalFlowPyrLK(
                old_gray,
                frame_gray,
                old_points,
                None,
                **lk_params
            )

            if new_points is not None and status is not None:
                good_new = new_points[status == 1]
                good_old = old_points[status == 1]

                for new, old in zip(good_new, good_old):
                    x_new, y_new = new.ravel()
                    x_old, y_old = old.ravel()

                    mask = cv2.line(
                        mask,
                        (int(x_new), int(y_new)),
                        (int(x_old), int(y_old)),
                        (0, 255, 0),
                        2
                    )

                    frame = cv2.circle(
                        frame,
                        (int(x_new), int(y_new)),
                        5,
                        (0, 0, 255),
                        -1
                    )

                output = cv2.add(frame, mask)
                old_gray = frame_gray.copy()
                old_points = good_new.reshape(-1, 1, 2)
            else:
                output = frame
        else:
            output = frame

        cv2.imshow("OpenCV Feature Tracking", output)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            old_gray, old_points = initialize_features(frame)
            mask = np.zeros_like(frame)
            print("特徴点をリセットしました。")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()