"""
ALIGNN-based stability prediction model.

ALIGNN (Atomistic Line Graph Neural Network) predicts the distance to the
convex hull from crystal structures. This module provides ALIGNN training
and inference capabilities.

When ALIGNN is not available, falls back to a simpler composition-based
surrogate model.
"""

import warnings
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import numpy as np

warnings.filterwarnings("ignore")

# Global model reference
_trained_model = None
_feature_scaler = None


def _get_alignn():
    """Try to import ALIGNN."""
    try:
        import alignn
        import alignn.models
        return True
    except ImportError:
        return False


def _get_torch():
    """Try to import torch."""
    try:
        import torch
        return torch
    except ImportError:
        return None


def train_alignn_model(
    structures: List,
    target_energies: np.ndarray,
    output_dir: str = "checkpoints",
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    val_split: float = 0.1,
    hidden_dim: int = 256,
) -> str:
    """
    Train an ALIGNN model for convex hull distance prediction.

    Args:
        structures: List of pymatgen Structure objects
        target_energies: Array of target energies (distance to hull, eV/atom)
        output_dir: Directory to save model checkpoints
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
        val_split: Fraction of data for validation
        hidden_dim: Hidden dimension of model

    Returns:
        Path to saved model checkpoint
    """
    torch = _get_torch()
    if torch is None:
        raise ImportError("PyTorch is required for ALIGNN training")

    if not _get_alignn():
        print("ALIGNN not available. Training composition-based surrogate instead.")
        return train_surrogate_model(
            structures, target_energies, output_dir, epochs, batch_size, learning_rate, val_split
        )

    try:
        from alignn.models import ALIGNN
        from alignn.data import StructureDataset, StructureDataLoader
        from pymatgen.io.ase import AseAtomsAdaptor

        print(f"Training ALIGNN model on {len(structures)} structures...")

        # Prepare data
        atoms_list = [AseAtomsAdaptor.get_atoms(s) for s in structures]

        # Create ALIGNN datasets
        target_dict = {i: float(e) for i, e in enumerate(target_energies)}

        train_dataset = StructureDataset(
            structures=atoms_list,
            target=target_dict,
            target_norm="normalize",
        )

        train_loader = StructureDataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )

        # Initialize model
        model = ALIGNN(
            atom_features=hidden_dim,
            edge_features=80,
            num_layers=4,
            num_chunks=1,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # Training loop
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0

            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}

                optimizer.zero_grad()
                output = model(batch)
                target = batch["target"]

                loss = torch.nn.functional.mse_loss(output.view(-1), target)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            scheduler.step()

            if epoch % 10 == 0:
                avg_loss = total_loss / len(train_loader)
                print(f"  Epoch {epoch}: loss = {avg_loss:.4f}")

        # Save model
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "alignn_model.pt"

        torch.save({
            "model_state_dict": model.state_dict(),
            "hidden_dim": hidden_dim,
            "target_mean": float(train_dataset.target_mean),
            "target_std": float(train_dataset.target_std),
        }, model_path)

        print(f"Model saved to {model_path}")
        return str(model_path)

    except Exception as e:
        warnings.warn(f"ALIGNN training failed: {e}. Using surrogate model.")
        return train_surrogate_model(
            structures, target_energies, output_dir, epochs, batch_size, learning_rate, val_split
        )


def train_surrogate_model(
    structures: List,
    target_energies: np.ndarray,
    output_dir: str = "checkpoints",
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    val_split: float = 0.1,
) -> str:
    """
    Train a surrogate ML model for energy prediction.

    Uses a simple neural network on composition/structure features
    when ALIGNN is not available.

    Args:
        structures: List of pymatgen Structure objects
        target_energies: Array of target energies
        output_dir: Directory to save model
        epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        val_split: Validation split

    Returns:
        Path to saved model
    """
    torch = _get_torch()
    if torch is None:
        # Use scikit-learn as fallback
        return train_sklearn_model(structures, target_energies, output_dir)

    from method.data_loader import extract_features_from_structure

    print(f"Training surrogate model on {len(structures)} structures...")

    # Extract features
    features_list = []
    for s in structures:
        try:
            feats = extract_features_from_structure(s)
            features_list.append(feats)
        except Exception:
            # Use zero features as fallback
            features_list.append({
                "num_elements": 0, "frac_comp_H": 0, "frac_comp_O": 0,
                "frac_comp_metals": 0, "avg_atomic_number": 0,
                "avg_electronegativity": 0, "std_electronegativity": 0,
                "avg_atomic_radius": 0, "max_electronegativity": 0,
                "min_electronegativity": 0, "volume_per_atom": 0,
                "density": 0, "num_atoms": 0,
                "lattice_a": 0, "lattice_b": 0, "lattice_c": 0,
                "lattice_alpha": 0, "lattice_beta": 0, "lattice_gamma": 0,
                "space_group": 0,
            })

    feature_names = list(features_list[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in features_list])
    y = target_energies

    # Replace any NaN/inf in features and targets
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    # Normalize features with NaN-safe scaling
    global _feature_scaler
    from sklearn.preprocessing import StandardScaler
    _feature_scaler = StandardScaler()

    # Check for zero-variance columns
    col_std = np.std(X, axis=0)
    col_std[col_std == 0] = 1.0  # Avoid division by zero
    X = (X - np.mean(X, axis=0)) / col_std

    # Clip normalized features to reasonable range
    X = np.clip(X, -10, 10)

    # Split data
    n_val = int(len(X) * val_split)
    indices = np.random.permutation(len(X))
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    # Clip features and targets to prevent NaN
    X_train_t = torch.clamp(X_train_t, -100, 100)
    y_train_t = torch.clamp(y_train_t, -10, 10)
    X_val_t = torch.clamp(X_val_t, -100, 100)
    y_val_t = torch.clamp(y_val_t, -10, 10)

    # Simple MLP model with smaller first layer
    model = torch.nn.Sequential(
        torch.nn.Linear(X_train_t.shape[1], 128),
        torch.nn.BatchNorm1d(128),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    )

    # Create loader first so scheduler can reference it
    dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, epochs=epochs, steps_per_epoch=len(loader)
    )
    loss_fn = torch.nn.MSELoss()

    best_val_loss = float("inf")
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            pred = model(X_batch).view(-1)
            loss = loss_fn(pred, y_batch)
            if np.isnan(loss.item()) or np.isinf(loss.item()):
                print("  Warning: NaN/inf loss, skipping batch")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).view(-1)
            val_loss = loss_fn(val_pred, y_val_t).item()
            if np.isnan(val_loss) or np.isinf(val_loss):
                print(f"  Warning: NaN/inf validation loss at epoch {epoch}, resetting model")
                # Reinit model
                for m in model.modules():
                    if isinstance(m, torch.nn.Linear):
                        torch.nn.init.xavier_uniform_(m.weight)
                        if m.bias is not None:
                            torch.nn.init.zeros_(m.bias)
                patience_counter += 1
                continue

        if epoch % 20 == 0:
            print(f"  Epoch {epoch}: val_loss = {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model state
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Ensure best_state exists
    if "best_state" not in dir() or best_val_loss == float("inf"):
        print("  Warning: no valid best model found, using current state")
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Load best model
    model.load_state_dict(best_state)

    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "surrogate_model.pt"

    # Use manual scaling params since we don't use StandardScaler
    scaler_mean = np.mean(X, axis=0)
    scaler_std = np.std(X, axis=0)
    scaler_std[scaler_std == 0] = 1.0

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_names": feature_names,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_std,
    }, model_path)

    print(f"Surrogate model saved to {model_path}")
    if best_val_loss != float("inf"):
        print(f"  Best validation MAE: {np.sqrt(best_val_loss):.3f} eV/atom")

    return str(model_path)


def train_sklearn_model(
    structures: List,
    target_energies: np.ndarray,
    output_dir: str = "checkpoints",
) -> str:
    """
    Train a Random Forest surrogate model for energy prediction.

    Fallback when PyTorch is not available.

    Args:
        structures: List of pymatgen Structure objects
        target_energies: Array of target energies
        output_dir: Directory to save model

    Returns:
        Path to saved model
    """
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from method.data_loader import extract_features_from_structure

    print(f"Training sklearn model on {len(structures)} structures...")

    # Extract features
    features_list = []
    for s in structures:
        try:
            feats = extract_features_from_structure(s)
            features_list.append(feats)
        except Exception:
            features_list.append({k: 0 for k in [
                "num_elements", "frac_comp_H", "frac_comp_O", "frac_comp_metals",
                "avg_atomic_number", "avg_electronegativity", "std_electronegativity",
                "avg_atomic_radius", "max_electronegativity", "min_electronegativity",
                "volume_per_atom", "density", "num_atoms",
                "lattice_a", "lattice_b", "lattice_c",
                "lattice_alpha", "lattice_beta", "lattice_gamma", "space_group",
            ]})

    feature_names = list(features_list[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in features_list])
    y = target_energies

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Random Forest
    model = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=10,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X_scaled, y)

    # Evaluate
    pred = model.predict(X_scaled)
    mae = np.mean(np.abs(pred - y))
    print(f"  Training MAE: {mae:.3f} eV/atom")

    # Save
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "sklearn_model.joblib"

    import joblib
    joblib.dump({"model": model, "scaler": scaler, "feature_names": feature_names}, model_path)

    print(f"Sklearn model saved to {model_path}")
    return str(model_path)


def predict_energy(
    structures: List,
    model_path: str = "checkpoints/surrogate_model.pt",
) -> np.ndarray:
    """
    Predict formation energies for a list of structures.

    Args:
        structures: List of pymatgen Structure objects
        model_path: Path to trained model

    Returns:
        Array of predicted energies (eV/atom)
    """
    from method.data_loader import extract_features_from_structure

    torch = _get_torch()
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu") if torch else None

    # Extract features
    features_list = []
    for s in structures:
        try:
            feats = extract_features_from_structure(s)
            features_list.append(feats)
        except Exception:
            features_list.append({k: 0 for k in [
                "num_elements", "frac_comp_H", "frac_comp_O", "frac_comp_metals",
                "avg_atomic_number", "avg_electronegativity", "std_electronegativity",
                "avg_atomic_radius", "max_electronegativity", "min_electronegativity",
                "volume_per_atom", "density", "num_atoms",
                "lattice_a", "lattice_b", "lattice_c",
                "lattice_alpha", "lattice_beta", "lattice_gamma", "space_group",
            ]})

    if torch and "model_state_dict" in checkpoint:
        # Handle empty structures
        if len(features_list) == 0:
            print("Warning: no structures to predict")
            return np.array([])

        # PyTorch model
        if "feature_names" in checkpoint:
            feature_names = checkpoint["feature_names"]
        else:
            feature_names = list(features_list[0].keys())

        X = np.array([[f.get(name, 0) for name in feature_names] for f in features_list])
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if "scaler_mean" in checkpoint:
            scaler_mean = checkpoint["scaler_mean"]
            scaler_scale = checkpoint["scaler_scale"]
            X = (X - scaler_mean) / scaler_scale

        X = np.clip(X, -10, 10)
        X_t = torch.tensor(X, dtype=torch.float32)

        # Build model matching the trained architecture
        model = torch.nn.Sequential(
            torch.nn.Linear(X_t.shape[1], 128),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        with torch.no_grad():
            pred = model(X_t).view(-1).numpy()

    else:
        # Sklearn model
        import joblib
        data = joblib.load(model_path)
        model = data["model"]
        scaler = data["scaler"]
        feature_names = data["feature_names"]

        X = np.array([[f.get(name, 0) for name in feature_names] for f in features_list])
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)

    return pred
