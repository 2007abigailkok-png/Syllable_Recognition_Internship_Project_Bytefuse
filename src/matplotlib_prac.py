'''
uv run python src/matplotlib_prac.py
'''


import matplotlib.pyplot as plt

x = [2, 4, 6, 4]
y = [3, 2, 4, 6]

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(x, y, color='orange', marker=(4, 0, 90), s = 100, alpha = 0.3, edgecolor = 'black')
ax.grid(True)
ax.set_xlim(0, 8)
ax.set_ylim(0, 8)
ax.set_title('My graph')
ax.set_xlabel('X variable')
ax.set_ylabel('Y variable')

plt.show()

experiments = [1, 2, 3, 4, 5]

model_a = [0.65, 0.72, 0.70, 0.81, 0.85]
model_b = [0.60, 0.68, 0.75, 0.77, 0.82]

fig, ax = plt.subplots(figsize = (8, 5))

ax.plot(experiments, model_a, label = 'Model A', color = 'blue')
ax.plot(experiments, model_b, label = 'Model B', color = 'red')
ax.legend()

ax.set_xlabel('Experiment')
ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1)

plt.show()

experiments = [1, 2, 3, 4, 5]

accuracy_a = [0.65, 0.72, 0.70, 0.81, 0.85]
accuracy_b = [0.60, 0.68, 0.75, 0.77, 0.82]

false_alarm_a = [0.20, 0.18, 0.15, 0.12, 0.10]
false_alarm_b = [0.25, 0.22, 0.19, 0.16, 0.14]

fig, ax = plt.subplots(1, 2, figsize = (12, 5))
ax[0].plot(experiments, model_a, label = 'Model A', color = 'blue')
ax[0].plot(experiments, model_b, label = 'Model B', color = 'red')
ax[0].legend()

ax[0].set_xlabel('Experiment')
ax[0].set_ylabel('Accuracy')
ax[0].set_ylim(0, 1)

ax[1].plot(experiments, model_a, label = 'Model A', color = 'blue')
ax[1].plot(experiments, model_b, label = 'Model B', color = 'red')
ax[1].legend()

ax[1].set_xlabel('Experiment')
ax[1].set_ylabel('Accuracy')
ax[1].set_ylim(0, 1)

plt.show()


matrix = [
    [80, 20],
    [10, 90]
]

fig, ax = plt.subplots(figsize = (8, 5))

image = ax.imshow(matrix)
ax.set_title('My heatmap')
ax.set_xlabel('Predicted class')
ax.set_ylabel('Actual class')

ax.set_xticks([0, 1])
ax.set_xticklabels(['Incorrect', 'Correct'])

ax.set_yticks([0, 1])
ax.set_yticklabels(["Incorrect", "Correct"])

for i in range(2):
    for j in range(2):
        ax.text(j, i, matrix[i][j])

fig.colorbar(image, ax = ax, label='Value Intensity')

plt.show()

10. Now, let's make you independent: adding your own plots
This is the part I really want you to be able to do.

Let's imagine you have a research question:

Does the number of syllables in a word affect the probability of detecting a pronunciation mistake?

You already have a heatmap investigating syllable error rate by word length.

But perhaps you want a more detailed visualisation.

Let's construct a boxplot of phoneme error rates across different word lengths.

First, we need to prepare the data.
word_lengths = []phoneme_errors = []for r in find(LV60)["rows"]:    word_lengths.append(int(r["n_syllables"]))    phoneme_errors.append(        r["errors"] / r["phonemes"] if r["phonemes"] else np.nan    )



This gives us two lists:
- The number of syllables in each word.
- The phoneme error rate for each recording.
Now the plotting code:
fig, ax = plt.subplots(figsize=(8, 5))data = [    [        e for n, e in zip(word_lengths, phoneme_errors)        if n == length and not np.isnan(e)    ]    for length in sorted(set(word_lengths))]labels = sorted(set(word_lengths))ax.boxplot(data, tick_labels=labels)ax.set_xlabel("Number of syllables")ax.set_ylabel("Phoneme error rate")ax.set_title("Phoneme error rate by word length")plt.show()











datacamp.com


There! You've created a completely new type of plot without Claude.

And notice how little Matplotlib code was actually necessary.

You can also save it directly:
save(fig, "phoneme_error_by_length.png")



If you put this inside build_plots(), add the filename to OUTPUTS and increment PLOT_VERSION.

One research caveat: these are recording-level PER values, and recordings may differ in word composition and number of phonemes. It would be worth displaying sample sizes alongside the distributions before drawing conclusions.

11. Some research considerations about your existing plots
Now that we've understood the code, I want to briefly step outside the programming and look at the analytical side.

There are some things I would investigate further.

1. Accuracy versus class imbalance

Your dataset may contain substantially more correctly pronounced syllables than incorrectly pronounced ones.

Consequently, a model could achieve high accuracy while missing a large proportion of actual mistakes.

I would pay particular attention to:
- Catch rate.
- False alarm rate.
- Precision.
- F1 score.
I wouldn't use overall accuracy as your primary measure of success.

2. Individual speaker variation

Your per-speaker plot is a good starting point.

I'd investigate whether certain speakers consistently produce more false alarms or missed mistakes.

That could reveal whether the model is sensitive to individual speech characteristics.

3. Noise robustness

Your noise-level plot is particularly interesting.

I'd want to know whether catch rate and false alarm rate deteriorate at the same rate as noise increases.

They don't necessarily have to.

4. Error-type differences

Your error-type heatmap is one of the most interesting visualisations in the report.

A model might be excellent at identifying omissions but relatively poor at identifying substitutions.

That distinction could be much more useful than simply knowing which model has the highest overall F1 score.

5. Sample sizes

This is something I'd like you to incorporate more consistently.

A catch rate of 90% based on ten mistakes is considerably less convincing than 90% based on 500 mistakes.

Your visualisations should ideally communicate how much data supports each estimate.

6. Be careful with aggregation.

Your score() function pools all syllables across recordings before calculating metrics.

This is a micro-averaged score, not the average performance across recordings or speakers.

That means recordings containing more syllables contribute more to the final result.

Neither approach is inherently wrong, but they answer different questions. I'd consider investigating both.

12. Your Matplotlib cheat sheet
Here's what I'd like you to become comfortable with. You don't need to memorise every argument; you need to recognise the functions and know what to look up.
What you want	Matplotlib
Scatterplot	ax.scatter(x, y)
Line graph	ax.plot(x, y)
Vertical bar chart	ax.bar(x, y)
Horizontal bar chart	ax.barh(x, y)
Histogram	ax.hist(x)
Boxplot	ax.boxplot(data)
Heatmap	ax.imshow(data)
Add text	ax.text(x, y, text)
Add annotation	ax.annotate(...)
Set title	ax.set_title()
Set x-axis label	ax.set_xlabel()
Set y-axis label	ax.set_ylabel()
Set axis limits	ax.set_xlim(), ax.set_ylim()
Add legend	ax.legend()
Add grid	ax.grid()
Create subplots	plt.subplots()
Save figure	fig.savefig()
Display figure	plt.show()

13. How I'd suggest we continue
I don't want you to just read this explanation and then forget everything tomorrow. The best way to learn Matplotlib is to start modifying your actual report yourself.

I'd suggest we do this interactively.
Your first three exercises
Exercise 1 · Beginner
Create a scatterplot

Using your existing results, plot the relationship between the number of syllables in a word and its phoneme error rate.

Practise:
- Preparing x and y variables.
- plt.subplots().
- ax.scatter().
- Axis labels and titles.


Exercise 2 · Intermediate
Compare distributions

Create a boxplot comparing PER across different models.

Practise:
- Grouping data.
- Boxplots.
- Multiple categories.
- Customising the x-axis.


Exercise 3 · Research application
Investigate model robustness

Create a plot comparing catch rate and false alarm rate across noise levels.

Practise:
- Multiple lines.
- Legends.
- Multiple series.
- Interpreting the results.


And one last thing: I genuinely think you're approaching the technical side of your internship in a good way. Having Claude generate the initial infrastructure isn't a problem. The important step is what you're doing now: going back through it, understanding the implementation, and becoming capable of extending it independently.

My suggestion is that we start with Exercise 1, but I won't give you the solution immediately. I'll give you the task, let you write the Matplotlib code, and then review it with you line by line, just as we do when you're practising programming for university.
