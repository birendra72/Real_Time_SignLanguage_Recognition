"""
Enhanced Training Script with Visual Progress

This script provides beautiful visual feedback during training with:
- Colorful progress bars
- Real-time metrics display
- Epoch summaries with emoji indicators  
- Performance tracking
- Live statistics updates
"""

import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import seaborn as sns
from pathlib import Path
from datetime import datetime
import time

# Add parent directory to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from src.models.mobilenet_lstm import create_model
from src.data.dataset import create_dataloaders


# ANSI color codes for beautiful terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def print_header(text):
    """Print colored header"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*70}")
    print(f"{text:^70}")
    print(f"{'='*70}{Colors.END}\n")


def print_section(emoji, title):
    """Print section header with emoji"""
    print(f"\n{Colors.BOLD}{emoji} {title}{Colors.END}")
    print(f"{'-'*70}")


def print_success(text):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")


def print_info(text):
    """Print info message"""
    print(f"{Colors.CYAN}ℹ {text}{Colors.END}")


def print_warning(text):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")


def print_error(text):
    """Print error message"""
    print(f"{Colors.RED}✗ {text}{Colors.END}")


class EnhancedTrainer:
    """
    Enhanced Model Trainer with Visual Feedback
    
    Args:
        config (dict): Configuration dictionary
        device (str): Device to use ('cuda' or 'cpu')
    """
    
    def __init__(self, config: dict, device: str = 'auto'):
        self.config = config
        
        # Print beautiful header
        print_header("🚀 ASL RECOGNITION MODEL TRAINING 🚀")
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print_section("💻", "System Configuration")
        print(f"  Device: {Colors.GREEN}{self.device}{Colors.END}")
        if torch.cuda.is_available():
            print(f"  GPU: {Colors.GREEN}{torch.cuda.get_device_name(0)}{Colors.END}")
            print(f"  CUDA Version: {Colors.GREEN}{torch.version.cuda}{Colors.END}")
        print()
        
        # Create model
        print_section("🏗️", "Building Model Architecture")
        self.model = create_model(config['model']).to(self.device)
        params = self._count_parameters()
        print(f"  Total parameters: {Colors.CYAN}{params:,}{Colors.END}")
        print(f"  Model: {Colors.CYAN}MobileNetV2 + Bi-LSTM{Colors.END}")
        print(f"  Classes: {Colors.CYAN}{config['model']['num_classes']}{Colors.END}")
        print_success("Model created successfully")
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training'].get('weight_decay', 1e-4)
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Create dataloaders
        print_section("📦", "Loading Dataset")
        self.train_loader, self.val_loader, self.test_loader = create_dataloaders(config)
        print_success(f"Dataloaders created: Train={len(self.train_loader)}, Val={len(self.val_loader)}, Test={len(self.test_loader)} batches")
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_path = None
        self.patience_counter = 0
        self.patience = config['training'].get('patience', 10)
        
        # Output directory
        self.output_dir = Path(config['data']['models_path'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create visualizations directory
        self.viz_dir = self.output_dir / 'visualizations'
        self.viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Training start time and epoch times
        self.start_time = None
        self.epoch_times = []
        
        # Per-class tracking for detailed metrics
        self.per_class_correct = None
        self.per_class_total = None
    
    def _count_parameters(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def train_epoch(self, epoch: int, total_epochs: int) -> tuple:
        """
        Train for one epoch with beautiful progress display
        
        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        desc = f"{Colors.BOLD}Epoch {epoch}/{total_epochs} [TRAIN]{Colors.END}"
        pbar = tqdm(self.train_loader, desc=desc, ncols=100, 
                   bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images, sequence_length=1)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            avg_loss = running_loss / (batch_idx + 1)
            acc = 100. * correct / total
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{acc:.2f}%'
            })
        
        avg_loss = running_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, epoch: int, total_epochs: int) -> tuple:
        """
        Validate on validation set with progress display
        
        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        desc = f"{Colors.BOLD}Epoch {epoch}/{total_epochs} [VAL]{Colors.END}  "
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=desc, ncols=100,
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]')
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images, sequence_length=1)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Update progress bar
                avg_loss = running_loss / (batch_idx + 1)
                acc = 100. * correct / total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{acc:.2f}%'
                })
        
        avg_loss = running_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def print_epoch_summary(self, epoch, train_loss, train_acc, val_loss, val_acc, improvement=False):
        """Print beautiful epoch summary"""
        print(f"\n{Colors.BOLD}{'─'*70}{Colors.END}")
        print(f"{Colors.BOLD}📊 Epoch {epoch} Summary{Colors.END}")
        print(f"{'─'*70}")
        print(f"  Train → Loss: {Colors.CYAN}{train_loss:.4f}{Colors.END} | Acc: {Colors.GREEN}{train_acc:.2f}%{Colors.END}")
        print(f"  Val   → Loss: {Colors.CYAN}{val_loss:.4f}{Colors.END} | Acc: {Colors.GREEN}{val_acc:.2f}%{Colors.END}")
        
        if improvement:
            print(f"  {Colors.GREEN}{'★'*10} NEW BEST MODEL! {'★'*10}{Colors.END}")
        
        # Get current learning rate
        current_lr = self.optimizer.param_groups[0]['lr']
        print(f"  Learning Rate: {Colors.YELLOW}{current_lr:.2e}{Colors.END}")
        print(f"{'─'*70}\n")
    
    def train(self, num_epochs: int = None):
        """
        Train the model with beautiful visual feedback
        
        Args:
            num_epochs (int): Number of epochs (uses config if None)
        """
        if num_epochs is None:
            num_epochs = self.config['training']['epochs']
        
        print_header(f"🎯 STARTING TRAINING - {num_epochs} EPOCHS 🎯")
        print_info(f"Early stopping patience: {self.patience} epochs")
        print_info(f"Target accuracy: 98.2%")
        print_info(f"Output directory: {self.output_dir}")
        print()
        
        self.start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch, num_epochs)
            
            # Validate
            val_loss, val_acc = self.validate(epoch, num_epochs)
            
            # Track epoch time
            epoch_time = time.time() - epoch_start
            self.epoch_times.append(epoch_time)
            
            # Update history
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Check for improvement
            improved = val_acc > self.best_val_acc
            
            # Print epoch summary
            self.print_epoch_summary(epoch, train_loss, train_acc, val_loss, val_acc, improved)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Save best model
            if improved:
                self.best_val_acc = val_acc
                self.best_model_path = self.output_dir / 'best_model.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': self.config
                }, self.best_model_path)
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print_warning(f"No improvement for {self.patience} epochs")
            
            # 🆕 Save latest checkpoint (every epoch)
            latest_checkpoint_path = self.output_dir / 'latest_checkpoint.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'train_loss': train_loss,
                'history': self.history,
                'config': self.config
            }, latest_checkpoint_path)
            
            # 🆕 Save visualizations and metrics after each epoch
            try:
                self.save_epoch_visualizations(epoch)
            except Exception as e:
                print_warning(f"Could not save visualizations: {e}")
            
            # Early stopping
            if self.patience_counter >= self.patience:
                print_header("⏹️  EARLY STOPPING TRIGGERED ⏹️")
                print_warning(f"No improvement for {self.patience} consecutive epochs")
                print_success(f"Best validation accuracy: {self.best_val_acc:.2f}%")
                break
        
        # Training completed
        elapsed_time = time.time() - self.start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = int(elapsed_time % 60)
        
        print_header("✅ TRAINING COMPLETED ✅")
        print_success(f"Training time: {hours}h {minutes}m {seconds}s")
        print_success(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print_success(f"Model saved to: {self.best_model_path}")
        print()
        
        # Plot final training curves
        self.plot_training_curves()
        
        # Save final metrics JSON
        self.save_metrics_json()
    
    def save_epoch_visualizations(self, epoch: int):
        """Save visualizations after each epoch"""
        # Create epoch-specific directory
        epoch_dir = self.viz_dir / f'epoch_{epoch}'
        epoch_dir.mkdir(parents=True, exist_ok=True)
        
        # Save training curves
        self.plot_training_curves(save_path=epoch_dir / 'training_curves.png')
        
        # Save per-class accuracy if we have validation data
        self.plot_per_class_accuracy(epoch, save_path=epoch_dir / 'per_class_accuracy.png')
        
        # Save metrics JSON
        metrics = {
            'epoch': epoch,
            'train_loss': self.history['train_loss'][-1],
            'train_acc': self.history['train_acc'][-1],
            'val_loss': self.history['val_loss'][-1],
            'val_acc': self.history['val_acc'][-1],
            'learning_rate': self.history['learning_rates'][-1],
            'best_val_acc_so_far': self.best_val_acc
        }
        
        if self.epoch_times:
            metrics['epoch_time_seconds'] = self.epoch_times[-1]
            metrics['avg_samples_per_second'] = len(self.train_loader.dataset) / self.epoch_times[-1]
        
        import json
        with open(epoch_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save summary text file
        with open(epoch_dir / 'summary.txt', 'w') as f:
            f.write(f"Epoch {epoch} Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Train Loss: {metrics['train_loss']:.4f}\n")
            f.write(f"Train Accuracy: {metrics['train_acc']:.2f}%\n")
            f.write(f"Val Loss: {metrics['val_loss']:.4f}\n")
            f.write(f"Val Accuracy: {metrics['val_acc']:.2f}%\n")
            f.write(f"Learning Rate: {metrics['learning_rate']:.2e}\n")
            f.write(f"Best Val Acc So Far: {metrics['best_val_acc_so_far']:.2f}%\n")
            if 'epoch_time_seconds' in metrics:
                f.write(f"Epoch Time: {metrics['epoch_time_seconds']:.1f}s\n")
                f.write(f"Training Speed: {metrics['avg_samples_per_second']:.1f} samples/sec\n")
        
        print_success(f"Visualizations saved to: {epoch_dir}")
    
    def save_metrics_json(self):
        """Save complete metrics history to JSON"""
        metrics_history = {
            f'epoch_{i+1}': {
                'train_loss': self.history['train_loss'][i],
                'train_acc': self.history['train_acc'][i],
                'val_loss': self.history['val_loss'][i],
                'val_acc': self.history['val_acc'][i],
                'learning_rate': self.history['learning_rates'][i],
                'epoch_time_seconds': self.epoch_times[i] if i < len(self.epoch_times) else None
            }
            for i in range(len(self.history['train_loss']))
        }
        
        import json
        metrics_path = self.output_dir / 'metrics_history.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics_history, f, indent=2)
        
        print_success(f"Metrics history saved to: {metrics_path}")
    
    def plot_per_class_accuracy(self, epoch: int, save_path: Path = None):
        """Plot per-class accuracy bar chart"""
        # Get per-class accuracy from validation set
        self.model.eval()
        
        class_names = self.train_loader.dataset.dataset.classes
        num_classes = len(class_names)
        class_correct = np.zeros(num_classes)
        class_total = np.zeros(num_classes)
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images, sequence_length=1)
                _, predicted = outputs.max(1)
                
                for label, pred in zip(labels, predicted):
                    class_total[label] += 1
                    if label == pred:
                        class_correct[label] += 1
        
        # Calculate accuracy per class
        class_accuracy = 100 * class_correct / (class_total + 1e-10)
        
        # Create bar plot
        plt.figure(figsize=(16, 6))
        colors = ['#2ecc71' if acc >= 90 else '#f39c12' if acc >= 70 else '#e74c3c' 
                  for acc in class_accuracy]
        bars = plt.bar(range(num_classes), class_accuracy, color=colors, alpha=0.7)
        
        plt.xlabel('ASL Class', fontsize=12)
        plt.ylabel('Accuracy (%)', fontsize=12)
        plt.title(f'Per-Class Validation Accuracy - Epoch {epoch}', fontsize=14, fontweight='bold')
        plt.xticks(range(num_classes), class_names, rotation=45, ha='right')
        plt.axhline(y=90, color='green', linestyle='--', alpha=0.3, label='90% threshold')
        plt.ylim(0, 105)
        plt.grid(axis='y', alpha=0.3)
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / 'per_class_accuracy.png', dpi=150, bbox_inches='tight')
        
        plt.close()
    
    def plot_training_curves(self, save_path: Path = None):
        """Plot and save beautiful training curves"""
        if not self.history['train_loss']:
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Loss plot
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(epochs, self.history['train_acc'], 'b-', label='Train Acc', linewidth=2)
        ax2.plot(epochs, self.history['val_acc'], 'r-', label='Val Acc', linewidth=2)
        ax2.axhline(y=98.2, color='g', linestyle='--', label='Target (98.2%)', alpha=0.5)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Learning rate plot
        ax3.plot(epochs, self.history['learning_rates'], 'orange', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        # Accuracy improvement
        val_acc_diff = [0] + [self.history['val_acc'][i] - self.history['val_acc'][i-1] 
                               for i in range(1, len(self.history['val_acc']))]
        colors = ['g' if x >= 0 else 'r' for x in val_acc_diff]
        ax4.bar(epochs, val_acc_diff, color=colors, alpha=0.6)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Val Acc Change (%)')
        ax4.set_title('Validation Accuracy Improvement per Epoch')
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plot_path = self.output_dir / 'training_curves.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print_success(f"Training curves saved to: {plot_path}")
        plt.close()
    
    def evaluate(self, use_best_model: bool = True):
        """
        Evaluate on test set with beautiful progress display
        
        Args:
            use_best_model (bool): Whether to load best model before evaluation
        """
        print_header("🧪 MODEL EVALUATION ON TEST SET 🧪")
        
        if use_best_model and self.best_model_path:
            print_info(f"Loading best model from: {self.best_model_path}")
            checkpoint = torch.load(self.best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print_success("Model loaded successfully")
        
        self.model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc=f"{Colors.BOLD}Testing{Colors.END}", ncols=100)
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images, sequence_length=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )
        accuracy = 100. * np.mean(np.array(all_preds) == np.array(all_labels))
        
        # Print results
        print_section("📊", "Test Results")
        print(f"  Accuracy:  {Colors.GREEN}{accuracy:.2f}%{Colors.END}")
        print(f"  Precision: {Colors.CYAN}{precision:.4f}{Colors.END}")
        print(f"  Recall:    {Colors.CYAN}{recall:.4f}{Colors.END}")
        print(f"  F1-Score:  {Colors.CYAN}{f1:.4f}{Colors.END}")
        print()
        
        if accuracy >= 98.0:
            print_success("🎉 Target accuracy achieved! (≥98%)")
        elif accuracy >= 95.0:
            print_info("✓ Good accuracy achieved (≥95%)")
        else:
            print_warning("More training may be needed")
        
        # Generate confusion matrix
        self.plot_confusion_matrix(all_labels, all_preds)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def plot_confusion_matrix(self, true_labels, pred_labels):
        """Plot and save beautiful confusion matrix"""
        cm = confusion_matrix(true_labels, pred_labels)
        
        # Normalize
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Get class names from dataset
        class_names = self.train_loader.dataset.dataset.classes
        
        # Plot
        plt.figure(figsize=(16, 14))
        sns.heatmap(cm_norm, annot=False, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Normalized Count'})
        plt.title('Normalized Confusion Matrix - ASL Recognition', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save
        cm_path = self.output_dir / 'confusion_matrix.png'
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        print_success(f"Confusion matrix saved to: {cm_path}")
        plt.close()


def main():
    """Main training function"""
    # Load configuration
    config_path = 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer
    trainer = EnhancedTrainer(config)
    
    # Train model
    trainer.train()
    
    # Evaluate on test set
    trainer.evaluate()
    
    print_header("🎊 ALL DONE! MODEL READY FOR DEPLOYMENT 🎊")


if __name__ == "__main__":
    main()
