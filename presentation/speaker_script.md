# Speaker script — talk (19 slides, ~17 min)

Deck: https://claude.ai/artifact/Y7zVTxUv2pwV7q3vofv8Fi (private until shared from the deck’s Share menu)

## 1. Think onboard, or ask the edge?

Hi everyone. Our project asks a simple question: a tiny drone has to recognise obstacles in its camera images many times per second. It can do that with a weak model on its own chip, or send the image over WiFi to a powerful computer nearby, the edge server. Which should it do, for each image? We tried to answer that with reinforcement learning, and compared it honestly against simple hand-written rules. Over the next 15 minutes I’ll show you every stage, from a toy simulator to real WiFi recordings, and what worked and what didn’t.

## 2. A palm-sized drone must spot obstacles 10 times a second

Our drone is a Crazyflie, a quadcopter that fits in your palm. Its chip is more like a calculator than a laptop. Every 100 milliseconds it gets a camera image and must answer: is there an obstacle, and is it left, centre or right? Option A is to think onboard: a small model, about 35 milliseconds, always on time, but less accurate. Option B is to offload: send the picture over WiFi to an edge server that runs a big, accurate model. When WiFi is good that takes about 48 milliseconds; when it’s bad, in our real recordings, up to 1.4 seconds. The catch: the drone cannot see the true WiFi quality. That decision, per image, is the whole project.

## 3. A late answer is worth nothing

Here is where the time goes. Onboard is always about 35 milliseconds. An offload has three parts: about 8 milliseconds to prepare the image, the WiFi trip, and 12 milliseconds for the big model. With good WiFi the total is about 48 milliseconds. As WiFi weakens the orange part grows, and at some point the answer arrives after the deadline. In the real world we later also tested a stricter 60 millisecond deadline, standing in for a faster drone. The key point: the WiFi part is the only thing that varies, and the drone has to guess it.

## 4. One number per method: average points per image

Scoring: plus one for a correct answer on time, zero for a wrong one on time, minus one for late or lost, because a late answer is dangerous. We report the average per image. Always thinking onboard gives about 0.75, the floor. Perfect WiFi would give about 0.95, the ceiling. The contestants: two trivial baselines; a ping rule; the probe rule, which also watches how long the last offload took and backs off after a slow one, our strongest hand-written rule; later an RSSI rule and a map rule; PPO, the reinforcement learner; and an oracle that cheats by seeing the true WiFi, so we know the upper bound. Because many differences are small, we keep tuning and testing data separate, compare everyone on the same flights, train PPO three times, and use paired confidence intervals.

## 5. Six steps, each one more realistic

We went step by step, each time making the setting more realistic. A simple simulator first, then NVIDIA’s Isaac Lab with a real drone model, then real WiFi measured with an ESP32 board in an apartment, then replaying those recordings and generating new apartments from them, then the real apartment rebuilt inside Isaac, and finally teams of drones sharing one WiFi plus measured camera accuracies. One constraint: our professor told us no drone hardware is available for now, so everything is simulation plus real WiFi recordings.

## 6. PPO learns well, but a good rule is just as good

Stage 1 is a toy simulator where WiFi quality is a hidden number between zero and one. On clean WiFi, PPO learned a near-perfect switch, 0.905, matching the oracle, but a simple ping threshold got 0.906. So no need for learning there. Then we added hidden slow-downs: the ping stays fast but photos take three times longer, like a crowded channel. The ping rule collapses to 0.722, worse than never offloading. The probe rule, which watches the last offload time, gets 0.830, and PPO 0.838, basically the same trick. Finally we trained PPO on many random networks and tested on 14 new ones: a rule simply re-tuned to each network always won or tied. Lesson one: calibrating to the real network matters more than the method.

## 7. Learning wins when WiFi depends on place

Stage 2 used Isaac Lab: a simulated Crazyflie flies a patrol in a 30 by 30 metre arena, and WiFi depends on distance and walls. Round 1: a tie, because walls also slow the ping, so the ping reveals them. Then we added interference zones where photos crawl but the ping looks normal; only memory of where they are can help. With slow-downs still on, everyone stayed onboard, which a separate check confirmed was correct. With raw x and y, the small network couldn’t carve out the small zones. Then we encoded position as sine and cosine waves at several scales, Fourier features. PPO scored 0.792 on all three runs, versus 0.762 for the best rule and 0.796 for the oracle: plus 0.030. We later stress-tested this win; slide 15 shows how it held up.

## 8. We measured real WiFi in an apartment

Since we have no drone hardware, we measured real WiFi with an ESP32, a cheap WiFi board. The laptop ran its own hotspot and acted as the edge server. Ten times a second the board sent a ping, sent 12 kilobytes, the size of one camera image, and timed it, and logged the signal strength. First we recorded at 13 spots around an apartment, from the desk to the patio outside. Then, to imitate a drone patrol, we walked the route three times: that recorded walk is our final exam for every method. The headline: the ping was about 3 milliseconds everywhere, while sending a photo went from 12 milliseconds at the desk up to 1.4 seconds near the patio. The hidden slow-down from our simulator, seen for real.

## 9. Pings stay flat while photo sends spike

This is the actual recording from the walk. The blue line at the bottom is the ping, flat around 3 milliseconds for all 15 minutes. The orange line is the slowest photo send in each 4-second window. It spikes past the 100 millisecond deadline again and again, and the spikes come back at the same places on each of the three loops: 92 percent of the really slow sends happened between the sofa and the patio. We also checked which clue predicts slow sends: the ping barely does, correlation 0.14; signal strength 0.36 and location 0.40 do much better. So the ping is the wrong clue, and signal strength is a cheap better one.

## 10. Real walk: a signal-strength rule ties PPO

Next we replayed the real recordings in the simulator. Everything learned only from the 13-spot map; the walk was the test. With the normal 100 millisecond deadline there is little to gain: real WiFi was good enough almost everywhere, even always offloading got 0.911. So we used a stricter 60 millisecond deadline. Now the best rule is the simplest one with the right clue: offload whenever the signal is stronger than minus 77 dBm, 0.868. PPO with signal strength scored 0.872, 0.870 and 0.853 on its three runs: a tie, not a win. Once a rule uses the right clue and is tuned to the place, there is little left for learning.

## 11. Made-up worlds made PPO too careful

A fair worry: maybe PPO only memorised that the patio is bad. So we built a generator of random apartments from the statistics of our recordings, with slow, hidden, bursty and dead areas, and trained PPO on thousands of them. On new made-up apartments PPO beat the best rule on all three runs, by about 0.013. Learning helps when trouble spots are varied and hidden. But on the real walk it lost: it offloaded only half the time while the oracle offloads 89 percent. Our real apartment turned out to be an easy one, and habits learned in harder worlds were too careful. Even the best signal cut-off differs, minus 62 versus minus 77 dBm.

## 12. Calibrate to the place, then learn

Back in Isaac Lab, we rebuilt the real apartment: the simulated drone patrols the walk’s route and its WiFi is replayed from the nearest recorded spot. In the simulator, PPO with signal strength and position won by about 0.005. But on the real walk the position policies lost: what they memorised about positions didn’t carry over, because real WiFi changes gradually and walk positions were only estimates. The one that won was PPO with signal strength only: 0.871 versus 0.867, on all three runs. Small, but the first consistent learner win on real data. We also tried pre-training on made-up worlds and more realistic made-up worlds; neither beat simply training in the right place. Lesson two: calibrate to the place, then learn.

## 13. Coordination is where learning clearly pays off

Now the setting where learning clearly helped. Three drones share one WiFi access point and one edge server. Photos share the same road: if everyone offloads at once, everyone arrives late. Always offloading collapses to 0.36 at 100 milliseconds and below zero at 60. We wrote two team rules, a signal-plus-teammates rule and taking turns. PPO got one extra input: what share of its teammates offloaded on the last tick. Tested on the real walk, with each drone replaying a different loop, teammate-aware PPO beat the best team rule on all three runs at both deadlines, up to 0.008, and later even more with five drones. Without the teammate input, it lost. Deciding who uses the shared road, and when, is hard to write as a rule but learnable.

## 14. The onboard model is far better than we assumed

Everything so far assumed the onboard model is 75 percent accurate and the edge model 95. That gap is what makes offloading worth the risk, so we measured it. Isaac Lab’s camera renderer crashed with our graphics driver, so we wrote a simple GPU renderer, made thousands of grey-scale frames labelled none, left, centre or right, and trained an onboard-sized and an edge-sized model. The onboard-sized model got 93.4 percent on normal scenes, the edge model 95.4: a 2-point gap, 5 on hard scenes. Rerunning with these accuracies, always thinking onboard is only 0.006 below the best rule, and PPO and the tuned rule are practically tied. Lesson: measure the accuracy gap before optimising offloading.

## 15. The learned-map win is real, but fragile

We went back and stress-tested the first win from Isaac Lab. First, we gave a rule the complete WiFi map: it scored 0.795, slightly better than PPO’s 0.792 and almost the oracle. So PPO didn’t beat a map; its value is learning the map from experience. Second, we moved one interference zone after training: PPO kept offloading in the new zone and dropped to 0.713, worse than never offloading. A memorised map breaks when the world changes. Third, with the random slow-downs back on, PPO with the wave features kept a small win of about 0.003, on all three runs.

## 16. Bigger teams, bigger gains from learning

Then we pushed the team result further. With the measured camera accuracy, teams of three still beat every team rule on the real walk, but by less, between 0.001 and 0.005, because thinking onboard is now almost as good. With five drones sharing one WiFi at the 100 millisecond deadline, teammate-aware PPO beat the best rule by 0.022 on all three runs: the largest real-data win in the whole project, about three times the three-drone margin. Crowding makes simple rules worse, and PPO adapts. At 60 milliseconds with five drones it was a tie, because offloading rarely pays at all.

## 17. What worked, what didn’t

Here is the scorecard. Learning worked in simulation from the start, but a well-tuned rule matched it whenever the ping told the story. It won clearly when drones had to coordinate over a shared WiFi, more so with five drones than three. A learned location map helped too, but a rule given the map does as well, and the learned map breaks if the layout changes. It did not transfer from made-up worlds to the real apartment, and our accuracy assumption was too generous. And we have not yet tested on a real flying drone.

## 18. Measure first, then learn what rules can’t

Five take-aways. One: calibration beats cleverness. Two: pings can lie; signal strength is a better cheap clue. Three: learning pays off most when drones must coordinate a shared WiFi, and more so the bigger the team. Four: a learner trained on many made-up worlds can be too cautious for an easier real place. Five: measure before you optimise; the real accuracy gap was much smaller than assumed. Next steps: real flights when hardware becomes available, more places and recordings, several and mobile ground stations, which we are working on now, and Isaac’s own camera rendering once the graphics-driver issue is fixed.

## 19. Questions?

Thank you. We’re happy to take questions. If you want more detail, we also have a 33-minute animated explainer video that walks through every step from the basics, plus the code, result tables and notes.
