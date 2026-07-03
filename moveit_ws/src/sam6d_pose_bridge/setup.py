from setuptools import find_packages, setup

package_name = "sam6d_pose_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", ["launch/sam6d_pose_bridge.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ai",
    maintainer_email="ai@example.com",
    description="Bridge ROS RGB-D bbox detections to SAM-6D pose estimation.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "sam6d_input_writer = sam6d_pose_bridge.sam6d_input_writer:main",
            "sam6d_pem_runner = sam6d_pose_bridge.sam6d_pem_runner:main",
        ],
    },
)
