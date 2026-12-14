"""Contract tests. These fixtures never enter a trajectory or training split."""
import math
import unittest

from control import controller_call, dispatch
from episode import target_met
from learning.schema import parse_call


class CommandsTest(unittest.TestCase):
    def setUp(self):
        self.pose = {a: {"xyz": [0.,y,.94], "yaw": 0., "closed": False}
                     for a,y in (("left",-.15),("right",.15))}

    def test_sync_relative(self):
        call = {"name":"move_by", "arguments":{"left_eef_position_delta":[.01,0,.08],
                "right_eef_position_delta":[.01,0,.08], "right_eef_rotation_delta_deg":[0,0,30]}}
        target = dispatch(call,self.pose)
        self.assertEqual(target["right"]["xyz"],[.01,.15,1.02])
        self.assertEqual(target["left"]["xyz"],[.01,-.15,1.02])
        self.assertAlmostEqual(target["right"]["yaw"],math.pi/6)
        self.assertFalse(target_met(call,target,self.pose))
        self.assertTrue(target_met(call,target,target))

    def test_atomic_rejection(self):
        for invalid in ([0,0,1.7], [True,0,1.], [0.,0,float("nan")]):
            with self.assertRaises(ValueError):
                dispatch({"name":"move_to","arguments":{
                    "left_eef_position":[.1,0,1.],"right_eef_position":invalid}}, self.pose)
            self.assertEqual(self.pose["left"]["xyz"],[0.,-.15,.94])

    def test_grip_template(self):
        c = parse_call("<tool_call><function=set_gripper><parameter=right_gripper>"
                       "close</parameter></function></tool_call>")
        t = dispatch(c, self.pose)
        self.assertTrue(t["right"]["closed"])
        self.assertFalse(t["left"]["closed"])
        self.assertEqual(controller_call(self.pose,t),c)

    def test_orientations(self):
        with self.assertRaises(ValueError):
            dispatch({"name":"move_to","arguments":{"right_eef_rotation_deg":[0,45,10]}},self.pose)
        c = controller_call(self.pose,self.pose)
        self.assertEqual(dispatch(c,self.pose),self.pose)
        self.assertEqual(dispatch({"name":"get_observation","arguments":{}},self.pose),self.pose)


if __name__ == "__main__":
    unittest.main()
