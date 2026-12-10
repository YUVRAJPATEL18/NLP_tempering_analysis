import type { SetupError } from "../types";

type Props = {
  error: SetupError | null;
};

export default function SetupBanner({ error }: Props) {
  return (
    <div className="banner banner-error" role="alert">
      <h2>Model not configured</h2>
      <p>
        {error?.message ??
          "No checkpoint is available, so screening is disabled. This app never shows demo predictions."}
      </p>
      {error?.hint && <p className="banner-hint">{error.hint}</p>}
      <ol className="banner-steps">
        <li>
          Place the trained checkpoint at <code>artifacts/models/best_checkpoint.pt</code>, or set{" "}
          <code>MODEL_CHECKPOINT_PATH</code> to its absolute path.
        </li>
        <li>
          Make sure the file comes from <code>kaggle_aiforge_checkpoint_train.py</code> and contains{" "}
          <code>model_state_dict</code> plus <code>page_threshold</code>.
        </li>
        <li>Restart the API server and reload this page.</li>
      </ol>
      <p className="banner-hint">
        The checkpoint is git-ignored. See <code>README.md</code>, section &ldquo;Checkpoint placement&rdquo;.
      </p>
    </div>
  );
}
