"""Rigid carried-body acceleration and reaction in one world frame."""
import numpy as np


def carried_body_reaction(mass, translation_acceleration, angular_velocity,
                          angular_acceleration, radius, gravity=(0.,0.,-9.80665)):
    tangential = np.cross(angular_acceleration, radius)
    centripetal = np.cross(angular_velocity, np.cross(angular_velocity, radius))
    acceleration = translation_acceleration + tangential + centripetal
    return mass * (np.asarray(gravity) - acceleration), acceleration, tangential, centripetal
