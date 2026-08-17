import torch
import torch.nn as nn
from einops import repeat

from layers.GRU_D.backbone import BackboneGRUD

class GRU_D(nn.Module):
    def __init__(
        self,
        args
    ):
        super().__init__()
        if args.seq_len_max_irr is not None and args.pred_len_max_irr is not None:
            self.n_steps = args.seq_len_max_irr + args.pred_len_max_irr
        else:
            self.n_steps = args.seq_len + args.pred_len
        self.n_features = args.enc_in
        self.rnn_hidden_size = args.d_model

        # create models
        self.model = BackboneGRUD(
            self.n_steps,
            self.n_features,
            self.rnn_hidden_size,
        )
        self.predict_layer = nn.Linear(self.rnn_hidden_size, self.n_features)
    
    def convert_to_delta(self, x_mark: torch.Tensor) -> torch.Tensor:
        # Ensure x_mark is of shape [batch_size, n_steps, n_features]
        batch_size, n_steps, n_features = x_mark.shape
        
        # Initialize delta tensor with the same shape as x_mark
        delta = torch.zeros((batch_size, n_steps, n_features), device=x_mark.device)
        
        # Calculate deltas for each feature
        # Use slicing to get the difference between current and previous timesteps
        delta[:, 1:, :] = x_mark[:, 1:, :] - x_mark[:, :-1, :]
        
        # The first time step can be set to zero or left as is
        # delta[:, 0, :] = 0  # Optional, already initialized to zero

        return delta

    def calculate_empirical_mean(self, x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        # Ensure x is of shape [batch_size, n_steps, n_features]
        # Ensure missing_mask is of the same shape and consists of binary values (0 or 1)
        
        # Invert the missing mask to get valid (observed) values
        valid_mask = 1 - missing_mask  # 1 for observed values, 0 for missing values
        
        # Multiply x by the valid mask to zero out missing values
        x_valid = x * valid_mask
        
        # Count the number of valid (observed) entries for each feature
        count_valid = valid_mask.sum(dim=1)  # Shape: [batch_size, n_features]
        
        # Calculate empirical mean, avoiding division by zero
        empirical_mean = x_valid.sum(dim=1) / count_valid
        empirical_mean[count_valid == 0] = 0  # Handle cases where no valid values exist

        return empirical_mean

    def fill_locf(self, x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        # Ensure x is of shape [batch_size, n_steps, n_features]
        batch_size, n_steps, n_features = x.shape
        
        # Create a tensor to store the indices of the last observed values
        last_observed_indices = torch.zeros((batch_size, n_features), dtype=torch.long, device=x.device)
        
        # Create a mask for valid (non-missing) values
        valid_mask = ~missing_mask.bool()
        
        # Use torch.arange to create a tensor of indices
        indices = torch.arange(n_steps, device=x.device).unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, n_features)
        
        # Update last_observed_indices with the most recent valid index for each feature
        last_observed_indices = torch.where(valid_mask, indices, last_observed_indices.unsqueeze(1))
        last_observed_indices, _ = torch.max(last_observed_indices, dim=1)
        
        # Create a tensor of the last observed values
        last_observed_values = x[torch.arange(batch_size).unsqueeze(1), last_observed_indices, torch.arange(n_features)]
        
        # Fill missing values with the last observed values
        return torch.where(missing_mask.bool(), last_observed_values.unsqueeze(1), x)

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor, x_mask: torch.Tensor, y: torch.Tensor, y_mark: torch.Tensor, y_mask: torch.Tensor, **kwargs) -> dict:
        x_mark = repeat(x_mark[:, :, 0], "b l -> b l n", n=x.shape[-1])
        y_mark = repeat(y_mark[:, :, 0], "b l -> b l n", n=y.shape[-1])
        x_padding = torch.zeros_like(y)
        X = torch.cat([x, x_padding], dim=1)
        missing_mask = torch.cat([x_mask, y_mask], dim=1)
        deltas = self.convert_to_delta(torch.cat([x_mark, y_mark], dim=1))
        empirical_mean = self.calculate_empirical_mean(X, missing_mask)
        X_filledLOCF = self.fill_locf(X, missing_mask)

        representation_collector, hidden_state = self.model(X, missing_mask, deltas, empirical_mean, X_filledLOCF)

        output = self.predict_layer(representation_collector)

        pred_len = y.shape[1]

        return {
                "pred": output[:, -pred_len:, :],
                "true": y,
                "mask": y_mask
            }