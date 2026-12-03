# Plant-trial reasoning

Original synthetic CC0 dataset. Each example asks how the observed growth of one fictional plant line differs between control and shade. Read the start and end measurements and compare average growth, not average final height. These are arithmetic labels about the table, not claims about real plants, cultivar selection, or cultivation advice.

The 4,800 records are 2,400 paired scenarios. Each pair has an identical table and a different focal line, yielding opposite signs. The splits contain 3,200 train, 800 validation, and 800 test rows. Tray structure and the labels stay within their source scenario; the generator checks a normalised signature across splits. Standard tables use three or five trays; half the test rows have seven or nine.

Parse input_json and target_json separately. Report direction accuracy, delta error in millimetres, and both-sides direction accuracy grouped by group. Without the focal line, the theoretical best direction accuracy within this paired design is 50%. This is a dataset control, not a learned result.
