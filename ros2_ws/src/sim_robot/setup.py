from glob import glob

from setuptools import find_packages, setup

setup(
    name='sim_robot',
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/sim_robot']),
        ('share/sim_robot', ['package.xml']),
        ('share/sim_robot/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=False,
    description='Mock M0609 / RG2 / D435i on the real ROS interfaces, backed by the MuJoCo simulation.',
    license='Apache-2.0',
    entry_points={'console_scripts': ['sim_robot = sim_robot.node:main']},
)
