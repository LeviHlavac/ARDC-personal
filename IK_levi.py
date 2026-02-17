import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

###Define Functions###
def compute_cable_lengths(rho):
    """
    Compute lengths of all 8 cables given a location
    Input - rho: 3x2 matrix, first column position, second column Euler angles
    Output -
    L: 1x8 vector of cables lengths
    robot_frame_attachment_points: 3x8 vector of robot frame attachment points
    """

    position = rho[:,0]
    attitude = rho[:,1]

    Cpo = compute_rotation_matrix(attitude).T

    L_3dim = np.zeros((8,3))
    robot_frame_attachment_points = np.zeros((8,3))
    L = np.zeros((8,1))

    for i in range(8):
        robot_frame_attachment_points[i,:] = position + Cpo@payload_attachment_points[:,i]
        L_3dim[i] = robot_frame_attachment_points[i,:] - anchorPoints[:,i]
        L[i] = np.linalg.norm(L_3dim[i])
    return L, robot_frame_attachment_points

def compute_rotation_matrix(orientation):
    """
    Compute rotation matrix from Euler angles (Z-Y-X)
    Input - orientation: Euler angle in radians
    Output - 3x3 rotation matrix
    """
    t1,t2,t3 = orientation

    c1,s1 = np.cos(t1),np.sin(t1)
    c2,s2 = np.cos(t2),np.sin(t2)
    c3,s3 = np.cos(t3),np.sin(t3)

    CPO = np.array(
        [
            [c2 * c3, c2 * s3, -s2],
            [s1 * s2 * c3 - c1 * s3, s1 * s2 * s3 + c1 * c3, s1 * c2],
            [c1 * s2 * c3 + s1 * s3, c1 * s2 * s3 - s1 * c3, c1 * c2],
        ]
    )
    return CPO

#Define Geometry
anchorPoints = np.array(
        [
            [-7.20, -5.44, 5.39],  # A1
            [-7.48, -5.15, 5.40],  # A2
            [-7.41, 5.19, 5.40],  # A3
            [-7.12, 5.47, 5.41],  # A4
            [7.22, 5.37, 5.41],  # A5
            [7.51, 5.08, 5.42],  # A6
            [7.43, -5.26, 5.39],  # A7
            [7.14, -5.54, 5.40],  # A8
        ]
    ).T

payload_attachment_points = np.array(
        [
            [0.503, -0.493, 0.000],  # p1
            [-0.510, 0.351, 0.998],  # p2
            [-0.503, -0.270, 0.000],  # p3
            [0.496, 0.356, 1.000],  # p4
            [-0.503, 0.493, 0.000],  # p5
            [0.500, -0.340, 0.999],  # p6
            [0.502, 0.275, -0.001],  # p7
            [-0.505, -0.346, 0.998],  # p8
        ]
    ).T

#Create Pose
pose = np.array(
    [
        [0, 0, 0],
        [0, 0, 0],
    ]
).T

#Compute cable lengths
cable_lengths,robot_frame_attachment_points = compute_cable_lengths(pose)
print("Cable Lengths are:")
print(cable_lengths)

###Plotting###

#Initialize Figure
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

#Create Points
anchor_x = anchorPoints[0,:]
anchor_y = anchorPoints[1,:]
anchor_z = anchorPoints[2,:]
payload_x = payload_attachment_points[0,:]
payload_y = payload_attachment_points[1,:]
payload_z = payload_attachment_points[2,:]


#Plot points
ax.scatter(anchor_x,anchor_y,anchor_z)
ax.scatter(payload_x,payload_y,payload_z)

#Plot lines
for i in range(8):
    ax.plot(
        [anchorPoints[0,i], robot_frame_attachment_points[i,0]],
        [anchorPoints[1,i], robot_frame_attachment_points[i,1]],
        [anchorPoints[2,i], robot_frame_attachment_points[i,2]],
        'r'
    )

plt.title('Geometric Visualization of IK')
plt.show()