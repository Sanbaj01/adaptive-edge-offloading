1024 drones x 3 episodes, seed 1000

| method | deadline_hit_rate | on_time_success | offload_rate | mean_reward | reward_occluded | reward_congested | minus_probe | ci95 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| always_onboard | 1.000 | 0.750 | 0.000 | 0.750 | 0.749 | 0.751 | -0.018 | 0.001 |
| always_offload | 0.415 | 0.394 | 1.000 | -0.191 | -0.993 | -0.868 | -0.959 | 0.020 |
| threshold | 0.952 | 0.774 | 0.352 | 0.727 | 0.749 | 0.272 | -0.041 | 0.003 |
| probe_rule | 0.995 | 0.773 | 0.140 | 0.768 | 0.749 | 0.712 | 0.000 | 0.000 |
| oracle | 0.993 | 0.815 | 0.360 | 0.809 | 0.749 | 0.751 | 0.041 | 0.001 |
