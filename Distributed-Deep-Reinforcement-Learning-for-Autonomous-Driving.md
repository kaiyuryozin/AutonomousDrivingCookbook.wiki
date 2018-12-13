# Distributed Deep Reinforcement Learning for Autonomous Driving
## Authors:
* Mitchell Spryn, Software Engineer II, Microsoft
* Aditya Sharma, Program Manager, Microsoft
* Dhawal Parkar, Software Engineer II, Microsoft
## Overview　概要
　このチュートリアルでは、クラウドコンピューティングのパワーを活用した自律的な運転のための分散型の深い強化学習モデルのトレーニング方法を学習します。  
このチュートリアルでは、深い学習ADモデルを大規模にトレーニングする方法について紹介します。  
このチュートリアルでは、AirSimシミュレーション環境を実行するバーチャルマシンノードのクラスタをセットアップし、モデルを訓練するためにノード間でトレーニングジョブを配布して強化学習を使用してAirSimのNeighborhood環境を車で操縦する方法を学習します 。  
このような4つのVMノードでのこのプロセスの視覚化は以下で見ることができます。  

![image01](https://github.com/Microsoft/AutonomousDrivingCookbook/raw/master/DistributedRL/car_driving_1.gif)　![image02](https://github.com/Microsoft/AutonomousDrivingCookbook/raw/master/DistributedRL/car_driving_2.gif)  
![image03](https://github.com/Microsoft/AutonomousDrivingCookbook/raw/master/DistributedRL/car_driving_3.gif)　![image04](https://github.com/Microsoft/AutonomousDrivingCookbook/raw/master/DistributedRL/car_driving_4.gif)  

ここで提供される手順では、Azureバッチサービスを使用してMicrosoft Azureでスピンアップされた仮想マシンを使用して、配布ジョブをスケジュールします。   
しかし、提示されたアイデアは、クラウドのプラットフォームやサービスに容易に拡張できます。   
また、実際にコードを実行してモデルを訓練することなくチュートリアルを行うことができます。  
コードを実行するには、アクティブなAzureサブスクリプションが必要で、トレーニングジョブを開始すると料金が発生します。 
 
### Who is this tutorial for?
* このチュートリアルは誰のためですか？
　このチュートリアルは、自律的な運転実践者を念頭に置いて設計されています。  
研究者だけでなく、業界の専門家は、このチュートリアルは、今後の作業のための良い出発点となることがわかります。  
このチュートリアルでは、シミュレーションデータから自律走行モデルを作成する方法を学ぶことに焦点を当てています。  
そのようなモデルを訓練する方法を示すために深い強化学習を使用していますが、チュートリアルではモデルの議論に入りますが、読者は強化学習の仕組みに精通していると想定しています。  
初級者は、特に深層学習に慣れていない方には、このチュートリアルの特定の面が難しいかもしれません。  
詳細は、前提条件のセクションを参照してください。

## Prerequisites and setup
### Background needed 必要な背景
　このチュートリアルでは、高度なユーザーと実践者を念頭に置いて設計されているため、読者が深い学習の背景を持ち、強化学習（報酬機能、エピソードなど）の基本概念に精通していることを前提としています。   
強化学習に役立つ入門を[ここ](https://medium.freecodecamp.org/deep-reinforcement-learning-where-to-start-291fb0058c01)で見つけることができます。

また、読者がAirSimシミュレーションプラットフォームに精通していることを強くお勧めします。  
このチュートリアルでは、[end-to-end deep learning for autonomous driving (自律走行チュートリアルのためのエンドツーエンドの深層学習)](https://github.com/Microsoft/AutonomousDrivingCookbook/blob/master/AirSimE2EDeepLearning/README.md)で導入された特定のコンセプトに基づいています。  
したがって、最初にこのチュートリアルを進めることをおすすめします。

## Environment Setup 環境設定
1. AnacondaをPython 3.5以上でインストールしてください。
1. Tensorflowをインストールする
1. h5pyをインストールする
1. Kerasをインストールする
1. AzCopyをインストールします。 AzCopy実行ファイルの場所をシステムパスに追加してください。
1. Azure Powershellの最新バージョンをインストールしてください。
1. Azure CLIの最新バージョンをインストールします。
1. その他の依存関係をインストールします。  
anaconda環境から、ルートまたは管理者として "InstallPackages.py"を実行します。   
これにより、以下のパッケージが環境にインストールされます。
```
jupyter
matplotlib v. 2.1.2
image
keras_tqdm
opencv
msgpack-rpc-python
pandas
numpy
scipy
```
### Simulator Package
* シミュレータパッケージ   
　　このクックブックのチュートリアルのためのAirSimシミュレーション環境のスタンドアロンビルドを作成しました。  
ここからビルドパッケージをダウンロードできます。  
ファイルサイズが大きいため、AzCopyの使用を検討してください。  
パッケージをダウンロードした後、パッケージを解凍してPowerShellコマンドを実行します。  

```
.\AD_Cookbook_Start_AirSim.ps1 neighborhood
```
近隣環境でシミュレータを起動します。

### Hardware　ハードウェア
　このチュートリアルは、NV6マシンを使用してAzureバッチで実行するように設計されています。  
トレーニング時間と料金は、スピンアップされるマシンの数によって異なります。  
クラスタサイズ4（つまりエージェントノード3つとパラメータサーバノード1つ）を使用して、モデルは最初から訓練するのに3日間かかりました。  
転送学習を使用して、モデルは6時間で訓練を受けました。  
大きなクラスターサイズを使用するとトレーニング時間が短縮されますが、追加料金もかかります。

デモの目的で、モデルを1台のマシンでトレーニングすることもできます。  
（下記の手順を参照）。   
このモデルでは、最初から訓練するのに最長5日間かかることがありますが、転送学習を使用して数時間で訓練することができます。  
モデルをローカルでトレーニングするには、GPUを搭載したマシンが必要です。

最終的に訓練されたモデルを実行するにはGPUが必要です。  
これは、ローカルマシンまたはNVシリーズAzure Data Science VMのいずれかです。  

## Structure of the tutorial チュートリアルの構造
　このチュートリアルを進めるにあたり、Jupyterの一連のノートブックに従います。  
最初のノートブックを使用してクラスタをセットアップし、次の順序でノートブックを進めてください。  
```
Step 0: Set up the cluster
Step 1: Explore the algorithm
Step 2: Launch the training job
Step 3: Run the model

　　ステップ0：クラスタを設定する
　　ステップ1：アルゴリズムを探索する
　　ステップ2：トレーニングジョブを開始する
　　ステップ3：モデルを実行する
```
モデルをローカルでトレーニングする場合は、ノートブックを次の順序で進めます。
```
Step 1: Explore the algorithm
Step 2A: Launch the local training job
Step 3: Run the model

　　ステップ1：アルゴリズムを探索する
　　ステップ2A：ローカルトレーニングジョブを開始する
　　ステップ3：モデルを実行する
```

