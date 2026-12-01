from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'vision_project'


def model_data():
    """Keep source and installed-space model loading identical, including optional local checkpoints."""
    result = []
    for component in ('CLIP', 'DINOv3', 'fastsam', 'sam2', 'sam3'):
        for folder, directories, files in os.walk(os.path.join('model', component)):
            directories[:] = [name for name in directories if name not in ('.git', '__pycache__', 'build', 'dist')]
            paths = [os.path.join(folder, name) for name in files if not name.endswith(('.pyc', '.DS_Store'))]
            if paths:
                result.append((os.path.join('share', package_name, folder), paths))
    return result


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'resource'), glob('resource/*.npy')+glob('resource/*.json')),
        (os.path.join('share', package_name), ['requirements.txt']),
    ]+model_data(),
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='ms-07',
    maintainer_email='ms-07@todo.todo',
    description='ROS RGB-D detection with SAM3 and SAM2.1-small/FastSAM plus DINOv3 hierarchy',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'detection = vision_project.detection:main',
            'detect_obj = vision_project.detect_obj:main',
            'pick = vision_project.pick:main',
        ],
    },
)
