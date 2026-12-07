"""Focused configuration overrides used by the training test suite."""

from copy import deepcopy

from configs.schema import _merge_config


_CASES = {
    'terrain_preview': {
        'task': {
            'locomotion': {
                'enabled': True,
                'height_range': [0.17, 0.33],
                'scut_ground_bars_fraction': 0.14,
                'scut_ground_bars_speed_levels': [0.5, 0.65, 0.8],
                'scut_ground_bars_variant_weights': [0.25, 0.3, 0.45],
                'scut_ground_compound_fraction': 0.08,
                'scut_ground_rough_slope_variant_weights': [0.45, 0.3, 0.25],
                'scut_ground_scale': 0.9,
                'scut_ground_single_side_fraction': 0.08,
                'scut_ground_speed_bump_fraction': 0.08,
                'scut_ground_speed_bump_height': [0.025, 0.05],
                'terrain': 'scut_ground',
                'terrain_seed': 157,
                'terrain_traversal': True,
            },
            'forward_command': [-1.6, 1.6],
            'yaw_command': [-4.0, 4.0],
        },
    },
    'isolated_bars': {
        'task': {
            'locomotion': {
                'enabled': True,
                'height_range': [0.17, 0.33],
                'scut_ground_bars_fraction': 0.18,
                'scut_ground_bars_reverse_probability': 0.25,
                'scut_ground_bars_speed_levels': [0.65, 0.8],
                'scut_ground_bars_variant_weights': [0.1, 0.25, 0.65],
                'scut_ground_compound_fraction': 0.14,
                'scut_ground_rough_slope_variant_weights': [0.15, 0.3, 0.55],
                'scut_ground_single_side_fraction': 0.04,
                'scut_ground_speed_bump_fraction': 0.04,
                'scut_ground_speed_bump_height': [0.025, 0.05],
                'terrain': 'scut_ground',
                'terrain_commands': {
                    'straight_bar_fraction': 1.0,
                    'straight_bar_heights': [0.18, 0.24],
                    'low_stair_fraction': 0.5,
                    'enabled': True,
                    'zero_yaw_probability': 0.7,
                    'stop_probability': 0.24,
                    'stop_duration_range': [1.4, 2.4],
                },
                'terrain_curriculum': {
                    'per_surface_direction': True,
                    'staged_bars': True,
                    'isolated_bars': True,
                    'enabled': True,
                },
                'terrain_seed': 739,
                'terrain_traversal': True,
            },
            'forward_command': [-2.5, 2.5],
            'yaw_command': [-10.0, 10.0],
        },
    },
    'staged_bars': {
        'task': {
            'locomotion': {
                'enabled': True,
                'height_range': [0.17, 0.33],
                'scut_ground_bars_fraction': 0.18,
                'scut_ground_bars_reverse_probability': 0.55,
                'scut_ground_bars_speed_levels': [0.65, 0.8],
                'scut_ground_bars_variant_weights': [0.2, 0.35, 0.45],
                'scut_ground_compound_fraction': 0.14,
                'scut_ground_rough_slope_variant_weights': [0.15, 0.3, 0.55],
                'scut_ground_single_side_fraction': 0.04,
                'scut_ground_speed_bump_fraction': 0.04,
                'scut_ground_speed_bump_height': [0.025, 0.05],
                'terrain': 'scut_ground',
                'terrain_commands': {
                    'straight_bar_fraction': 1.0,
                    'straight_bar_heights': [0.18, 0.24],
                    'low_stair_fraction': 0.5,
                    'enabled': True,
                    'zero_yaw_probability': 0.7,
                    'stop_probability': 0.24,
                    'stop_duration_range': [1.4, 2.4],
                },
                'terrain_curriculum': {
                    'per_surface_direction': True,
                    'staged_bars': True,
                    'enabled': True,
                },
                'terrain_seed': 739,
                'terrain_traversal': True,
            },
            'forward_command': [-2.5, 2.5],
            'yaw_command': [-10.0, 10.0],
        },
    },
    'transition_lanes': {
        'task': {
            'locomotion': {
                'enabled': True,
                'height_range': [0.17, 0.33],
                'terrain': 'transitions',
                'terrain_seed': 311,
                'terrain_traversal': True,
                'command_speed_levels': [0.1, 0.2, 0.35, 0.55, 0.8, 1.2, 1.6, 2.0, 2.5],
            },
            'forward_command': [-2.5, 2.5],
            'yaw_command': [-4.0, 4.0],
        },
    },
    'braking_control': {
        'task': {
            'locomotion': {
                'enabled': True,
            },
            'scut_rough_reward': {
                'braking': {
                    'enabled': True,
                    'recovery_seconds': 0.9,
                    'recovery_speed_weight': 0.65,
                },
            },
        },
    },
    'braking_true_speed': {
        'task': {
            'locomotion': {
                'enabled': True,
                'actor_true_forward_speed': True,
            },
            'scut_rough_reward': {
                'braking': {
                    'enabled': True,
                    'recovery_seconds': 0.9,
                    'recovery_speed_weight': 0.65,
                },
            },
        },
    },
    'delay_flat': {
        'task': {
            'locomotion': {
                'enabled': True,
                'actor_history_steps': 5,
                'leg_target_delay_steps': [4, 9],
                'wheel_target_delay_steps_range': [5, 11],
                'imu_obs_delay_steps': [1, 4],
                'wheel_armature': 0.005,
            },
            'domain_randomization': {
                'enabled': True,
                'nominal_probability': 0.15,
                'contact_friction': [0.5, 0.65, 0.8, 0.95, 1.15],
                'body_mass_scale': [0.9, 1.25],
                'com_jitter_xyz': [0.02, 0.02, 0.02],
                'spring_force_scale': [0.4, 1.15],
                'leg_kp_scale': [0.6, 1.15],
                'leg_kv_scale': [0.75, 1.35],
                'wheel_kv_scale': [0.5, 1.15],
                'wheel_armature_scale': [0.5, 1.6],
                'hips': {
                    'frictionloss_delta': [0.0, 0.25],
                    'damping_delta': [0.0, 0.1],
                },
                'wheels': {
                    'frictionloss_delta': [0.0, 0.1],
                    'damping_delta': [0.0, 0.12],
                },
            },
        },
    },
    'delay_terrain': {
        'task': {
            'locomotion': {
                'enabled': True,
                'terrain': 'scut_ground',
                'terrain_traversal': True,
                'actor_history_steps': 5,
                'leg_target_delay_steps': [4, 9],
                'wheel_target_delay_steps_range': [5, 11],
                'imu_obs_delay_steps': [1, 4],
                'wheel_armature': 0.005,
            },
            'domain_randomization': {
                'enabled': True,
                'nominal_probability': 0.15,
                'contact_friction': [0.45, 0.6, 0.75, 0.9, 1.05, 1.2],
                'body_mass_scale': [0.9, 1.25],
                'com_jitter_xyz': [0.02, 0.02, 0.02],
                'spring_force_scale': [0.4, 1.15],
                'leg_kp_scale': [0.6, 1.15],
                'leg_kv_scale': [0.75, 1.35],
                'wheel_kv_scale': [0.5, 1.15],
                'wheel_armature_scale': [0.5, 1.6],
                'hips': {
                    'frictionloss_delta': [0.0, 0.25],
                    'damping_delta': [0.0, 0.1],
                },
                'wheels': {
                    'frictionloss_delta': [0.0, 0.1],
                    'damping_delta': [0.0, 0.12],
                },
            },
        },
    },
    'symmetric_terrain': {
        'task': {
            'locomotion': {
                'enabled': True,
                'terrain': 'scut_ground',
                'terrain_traversal': True,
                'actor_history_steps': 5,
                'leg_target_delay_steps': [4, 11],
                'leg_target_lpf_tau_s': [0.0, 0.012],
                'wheel_target_delay_steps_range': [5, 11],
                'imu_obs_delay_steps': [1, 4],
                'wheel_armature': 0.005,
            },
            'domain_randomization': {
                'enabled': True,
                'nominal_probability': 0.15,
                'contact_friction': [0.45, 0.6, 0.75, 0.9, 1.05, 1.2],
                'body_mass_scale': [0.82, 1.25],
                'com_jitter_xyz': [0.02, 0.02, 0.02],
                'spring_force_scale': [0.4, 1.25],
                'leg_kp_scale': [0.6, 1.15],
                'leg_kv_scale': [0.35, 1.25],
                'wheel_kv_scale': [0.5, 1.15],
                'wheel_armature_scale': [0.5, 1.6],
                'hips': {
                    'frictionloss_delta': [0.0, 0.25],
                    'damping_delta': [0.0, 0.1],
                },
                'wheels': {
                    'frictionloss_delta': [0.0, 0.1],
                    'damping_delta': [0.0, 0.12],
                },
            },
            'scut_rough_reward': {
                'tracking': {
                    'forward_deadband': 0.04,
                    'yaw_deadband': 0.05,
                    'forward_reward_weight': 2.8,
                    'forward_error_clip': 2.0,
                    'forward_error_width': 0.25,
                    'forward_error_scale': 0.65,
                    'vel_height_gate_enabled': True,
                    'vel_height_gate_flat_only': True,
                    'vel_height_gate_full_error': 0.04,
                    'vel_height_gate_zero_error': 0.09,
                    'yaw_reward_weight': 1.6,
                    'yaw_error_clip': 2.5,
                    'yaw_error_width': 0.35,
                    'spin_yaw_threshold': 4.5,
                    'pitch_penalty_weight': 2.2,
                    'ground_pitch_error_weight': 0.35,
                    'ground_pitch_rate_weight': 0.12,
                    'roll_penalty_weight': 2.6,
                    'flat_roll_error_weight': 0.6,
                    'flat_roll_rate_weight': 0.15,
                    'height_reward_weight': 1.3,
                    'height_error_width': 0.0012,
                    'height_error_scale': 12.0,
                },
                'motion': {
                    'action_delta_weight': 0.016,
                    'leg_action_curvature_weight': 0.035,
                    'wheel_action_curvature_weight': 0.014,
                    'leg_action_overflow_weight': 0.25,
                    'wheel_acceleration_weight': 2e-06,
                    'leg_velocity_weight': 0.0035,
                    'wheel_gap_threshold_weight': 1.1,
                },
            },
        },
        'ppo': {
            'algorithm': {
                'symmetry': {
                    'enabled': True,
                },
            },
        },
    },
    'short_push': {
        'task': {
            'locomotion': {
                'enabled': True,
                'special_mode_commands': {
                    'enabled': True,
                    'rel_standing_envs': 0.2,
                    'resampling_time_range': [2.5, 6.0],
                    'require_stable': True,
                    'normal_forward_range': [-2.5, 2.5],
                    'normal_yaw_range': [-4.5, 4.5],
                    'modes': [{'name': 'dash', 'rel_envs': 0.28, 'iteration_start': 0, 'iteration_end': -1, 'lin_vel_x': [[-2.5, -1.8], [1.8, 2.5]], 'ang_vel_z': [[-4.5, 4.5]]}, {'name': 'spin_low', 'rel_envs': 0.14, 'iteration_start': 0, 'iteration_end': -1, 'lin_vel_x': [[-0.1, 0.1]], 'ang_vel_z': [[-7.0, -4.5], [4.5, 7.0]]}, {'name': 'spin_mid', 'rel_envs': 0.12, 'iteration_start': 0, 'iteration_end': -1, 'lin_vel_x': [[-0.1, 0.1]], 'ang_vel_z': [[-10.0, -7.0], [7.0, 10.0]]}],
                    'start_stop': {
                        'flat_episode_fraction': 0.2,
                    },
                },
            },
            'forward_command': [-2.5, 2.5],
            'yaw_command': [-10.0, 10.0],
            'scut_rough_reward': {
                'flat_start_stop': {
                    'launch_reverse_weight': 0.15,
                    'park_position_weight': 0.15,
                    'park_pitch_rate_weight': 0.08,
                },
            },
        },
    },
    'parking_band': {
        'task': {
            'scut_rough_reward': {
                'flat_start_stop': {
                    'launch_reverse_weight': 0.15,
                    'park_position_weight': 0.35,
                    'park_pitch_rate_weight': 0.14,
                    'park_pitch_band_weight': 0.05,
                    'park_leg_curvature_weight': 0.045,
                    'park_wheel_curvature_weight': 0.03,
                },
            },
        },
    },
    'stepdown_brake': {
        'task': {
            'locomotion': {
                'enabled': True,
                'terrain': 'scut_ground',
                'terrain_traversal': True,
                'terrain_commands': {
                    'enabled': True,
                    'stop_probability': 0.24,
                    'stop_duration_range': [1.4, 2.4],
                },
            },
            'scut_rough_reward': {
                'braking': {
                    'enabled': True,
                    'preserve_across_airborne': True,
                    'terrain_surfaces': True,
                    'recontact_trigger': True,
                    'recovery_seconds': 1.5,
                    'recovery_speed_weight': 0.65,
                    'distance_weight': 0.7,
                },
            },
        },
    },
    'scut_terrain': {
        'task': {
            'locomotion': {
                'enabled': True,
                'terrain': 'scut_ground',
                'terrain_traversal': True,
                'terrain_commands': {
                    'enabled': True,
                },
                'terrain_curriculum': {
                    'enabled': True,
                },
                'events': {
                    'enabled': True,
                },
                'special_mode_commands': {
                    'enabled': True,
                    'rel_standing_envs': 0.12,
                    'resampling_time_range': [2.5, 6.0],
                    'require_stable': True,
                    'normal_forward_range': [-2.5, 2.5],
                    'normal_yaw_range': [-4.5, 4.5],
                    'modes': [{'name': 'dash', 'rel_envs': 0.3, 'iteration_start': 0, 'iteration_end': -1, 'lin_vel_x': [[-2.5, -1.8], [1.8, 2.5]], 'ang_vel_z': [[-4.5, 4.5]]}, {'name': 'spin_low', 'rel_envs': 0.15, 'iteration_start': 0, 'iteration_end': -1, 'lin_vel_x': [[-0.1, 0.1]], 'ang_vel_z': [[-7.0, -4.5], [4.5, 7.0]]}, {'name': 'spin_mid', 'rel_envs': 0.15, 'iteration_start': 0, 'iteration_end': -1, 'lin_vel_x': [[-0.1, 0.1]], 'ang_vel_z': [[-10.0, -7.0], [7.0, 10.0]]}],
                },
            },
            'scut_rough_reward': {
                'tracking': {
                    'vel_height_gate_flat_only': True,
                },
                'braking': {
                    'enabled': True,
                },
            },
            'forward_command': [-2.5, 2.5],
            'yaw_command': [-10.0, 10.0],
        },
    },
}


def config_case(name):
    return _merge_config(deepcopy(_CASES[name]))
