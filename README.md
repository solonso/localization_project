# localization-project

#### Run using project using launch file

#### Description of each class has been added as the doc string.

## Simulation
project is isolated (dont need any file from anywhere except for basic requirements i.e stonefish_ros)

can run basic simulation using following cmd:
```bash
roslaunch localization_project turtlebot_basic.launch

```

project should run using following:
```bash 
roslaunch localization_project simulatuin.launch
```
## Camera
```bash
 Horizontal Coverage Calculation

Your camera has a horizontal FOV of 87°.

If you rotate the camera with no overlap, the number of images needed is:
Number of images (no overlap)=360°87°≈4.14⇒5 images (rounded up)
Number of images (no overlap)=87°360°​≈4.14⇒5 images (rounded up)

But this would result in no overlap, which might cause stitching errors or missing data at edges.
```
ICP stands for Iterative Closest Point
## project structure:
![Alt Text](proj_structure.png)
