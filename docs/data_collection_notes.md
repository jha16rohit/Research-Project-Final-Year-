We collected two datasets. The heart data came from four hospitals, and FLamby was only the toolkit that pointed us to it. The second is the CDC diabetes data. We cleaned the heart data into the 10 features and the 740 patients FLamby uses. For CDC we made 10 pretend hospitals of 1,000 patients each.

Each patient got one of four roles:

Training: each hospital trains its own local model on these patients.
Reference: a small set the server keeps to judge whether a hospital's update looks trustworthy.
Calibration: used later to tune the fix.
Test: locked away and used only for the final scores.


