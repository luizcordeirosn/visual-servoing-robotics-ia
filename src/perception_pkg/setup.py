from setuptools import find_packages, setup

package_name = "perception_pkg"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "ultralytics", "opencv-python"],
    zip_safe=True,
    maintainer="luizcsneto",
    maintainer_email="luizcsneto@outlook.com",
    description="TODO: Package description",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "vision_node = perception_pkg.vision_node:main",
            "detector_service_node = perception_pkg.detector_service_node:main",
            "homography_node = perception_pkg.homography_node:main",
            "mobile_camera_node = perception_pkg.mobile_camera_node:main",
        ],
    },
)
