import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'swarm_nav'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kanishk',
    maintainer_email='kanishknp02@gmail.com',
    description='Multi-robot swarm navigation for warehouse exploration',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'yolo_vision_node        = swarm_nav.yolo_vision_node:main',
            'vision_memory_node      = swarm_nav.vision_memory_node:main',
            'world_object_mapper_node = swarm_nav.world_object_mapper_node:main',
        ],
    },
)