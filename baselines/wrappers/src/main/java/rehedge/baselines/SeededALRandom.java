package rehedge.baselines;

import com.github.javacliparser.IntOption;
import moa.classifiers.active.ALRandom;
import moa.core.ObjectRepository;
import moa.tasks.TaskMonitor;

/** Exposes ALRandom's inherited RNG seed without changing its query logic. */
public class SeededALRandom extends ALRandom {
    private static final long serialVersionUID = 1L;

    public IntOption exposedSeedOption = new IntOption(
            "exposedSeed", 'x', "Seed passed to ALRandom's inherited RNG.", 1);

    @Override
    public void prepareForUseImpl(TaskMonitor monitor, ObjectRepository repository) {
        super.prepareForUseImpl(monitor, repository);
        setRandomSeed(this.exposedSeedOption.getValue());
        resetLearning();
    }
}
