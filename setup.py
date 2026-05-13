from setuptools import setup, find_packages

setup(
    name='stress-strain-analyser',
    version='1.0.0',
    author='Shubham Nehate',
    description='Automated stress-strain curve fitting and brittle-ductile failure classification',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.24',
        'scipy>=1.10',
        'pandas>=2.0',
        'matplotlib>=3.7',
        'openpyxl>=3.1',
    ],
    python_requires='>=3.9',
    entry_points={
        'console_scripts': [
            'ssa=main:main',
        ],
    },
)
