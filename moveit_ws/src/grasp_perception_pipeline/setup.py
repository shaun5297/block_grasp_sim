from setuptools import find_packages, setup

package_name = "grasp_perception_pipeline"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/banana_grasp_perception.launch.py"]),
        (
            f"share/{package_name}/scripts",
            ["scripts/fastsam_roi_infer.py", "scripts/anygrasp_infer.py"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ai",
    maintainer_email="ai@example.com",
    description="VLM/FastSAM/AnyGrasp ROS2 perception pipeline.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "fastsam_roi_masker = grasp_perception_pipeline.fastsam_roi_masker:main",
            "mask_pointcloud_cropper = grasp_perception_pipeline.mask_pointcloud_cropper:main",
            "anygrasp_runner = grasp_perception_pipeline.anygrasp_runner:main",
        ],
    },
)
