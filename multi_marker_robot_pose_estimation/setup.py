import ament_virtualenv
from setuptools import find_packages, setup

package_name = "multi_marker_robot_pose_estimation"

setup(
    cmdclass={
        "install": ament_virtualenv.AmentVirtualenvInstall,
        "develop": ament_virtualenv.AmentVirtualenvDevelop,
    },
    name=package_name,
    version="0.1.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "requirements.txt"]),
    ],
    install_requires=["ament_virtualenv", "setuptools"],
    zip_safe=True,
    maintainer="Wouter Caarls",
    maintainer_email="W.Caarls@tudelft.nl",
    description="Package to estimate the robot pose",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            f"mm_pose_estimator = {package_name}.mm_pose_estimator:main",
        ],
    },
)
