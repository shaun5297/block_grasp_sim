from setuptools import find_packages, setup

package_name = "vlm_bbox_detector"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/vlm_bbox_detector.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ai",
    maintainer_email="ai@example.com",
    description="Instruction-conditioned 2D bbox detector using MiniCPM-V through llama.cpp.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vlm_bbox_node = vlm_bbox_detector.vlm_bbox_node:main",
        ],
    },
)
