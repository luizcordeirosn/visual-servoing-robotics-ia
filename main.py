import cv2

from src.vision_lib.detector_service import DetectorService
from src.vision_lib.geometry_service import GeometryService


def main():
    detector = DetectorService()
    geometry = GeometryService()

    img = cv2.imread(r"assets/image.jpeg")

    results = detector.detect(img)

    target_cx, target_cy = map(int, results[0]["center"])
    img_class = results[0]["class"]
    cv2.circle(img, (target_cx, target_cy), 5, (0, 255, 0), -1)
    cv2.rectangle(
        img,
        (int(results[0]["bbox"][0]), int(results[0]["bbox"][1])),
        (int(results[0]["bbox"][2]), int(results[0]["bbox"][3])),
        (255, 0, 0),
        2,
    )

    h, w = img.shape[:2]

    img_resized = cv2.resize(img, (int(w / 2), int(h / 2)))
    cv2.imshow("Visual Servoing - Target Image", img_resized)

    cv2.waitKey(0)

    current_img = cv2.imread("assets/current_image.jpeg")
    geometry.update_homography(img, current_img)

    current_img_results = detector.detect(current_img)

    for result in current_img_results:
        if result["class"] == img_class:
            current_img_result = result

    if current_img_result:
        centroid_B = current_img_result["center"]

        cv2.circle(
            current_img, (int(centroid_B[0]), int(centroid_B[1])), 5, (0, 255, 0), -1
        )
        cv2.rectangle(
            current_img,
            (
                int(current_img_result["bbox"][0]),
                int(current_img_result["bbox"][1]),
            ),
            (
                int(current_img_result["bbox"][2]),
                int(current_img_result["bbox"][3]),
            ),
            (255, 0, 0),
            2,
        )

        h, w = current_img.shape[:2]

        current_img_resized = cv2.resize(current_img, (int(w / 2), int(h / 2)))
        cv2.imshow("Visual Servoing - Current Image", current_img_resized)
        cv2.waitKey(0)

        error, _ = geometry.compute_error(centroid_B, (target_cx, target_cy))
        print(f"Erro Visual Servoing => Delta U: {error[0]}, Delta V: {error[1]}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
