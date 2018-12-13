Autonomous Driving using End-to-End Deep Learning: an AirSim tutorial
## Authors:
Mitchell Spryn, Software Engineer II, Microsoft
Aditya Sharma, Program Manager, Microsoft
# Overview
このチュートリアルでは、AirSimシミュレーション環境から収集したデータを使用して、自律走行のためのエンドツーエンドの深い学習モデルをトレーニングし、テストする方法を学習します。 AirSimのマウンテン/ランドスケープマップの一部を車に乗せる方法を学ぶためのモデルを訓練し、ビジュアル入力用の1つの正面向きウェブカメラを使用します。 そのようなタスクは、通常、自律走行の「こんにちはの世界」とみなされますが、このチュートリアルを終了すると、自分で新しいアイデアを探索するのに十分なバックグラウンドが得られます。 このチュートリアルでは、エンドツーエンドの深い学習方法で作業する際の実践的な側面やニュアンスについても学習します。

実際のモデルの短いサンプルは次のとおりです。
![](https://github.com/Microsoft/AutonomousDrivingCookbook/raw/master/AirSimE2EDeepLearning/car_driving.gif)

# Structure of this tutorial 
このチュートリアルで紹介するコードは、CNTK、TensorFlow、Theanoの上で実行できる高度な深い学習Python APIであるKerasで書かれています。 ケラスでは、あなたが選んだ深い学習フレームワークで簡単に使用できるようになり、初心者にとって理想的な選択肢になり、最も一般的なフレームワークに付随する学習曲線がなくなります。

このチュートリアルは、Pythonのノートブックの形であなたに提示されます。 Pythonのノートブックでは、指示と説明を読みやすく、同じファイルにコードを書き込んで実行することができ、ブラウザのウィンドウで快適に作業できます。 あなたは次のノートを順番に調べます：

[DataExplorationAndPreparation]()

[TrainModel]()

[TestModel]()

以前にPythonノートブックで作業したことがない人は、ドキュメントをチェックアウトすることを強くお勧めします。

# Prerequisites and setup

## Background needed
あなたは、ニューラルネットワークと深い学習の基礎に精通している必要があります。 LSTMや強化学習などの高度な概念を知っている必要はありませんが、畳み込みニューラルネットワークの仕組みを知っておく必要があります。 短い時間で強いバックグラウンドを得るための本当に良い出発点は、マイケル・ニールセンが書いたトピックについてのこの非常にお勧めの本です。 無料で、非常に短く、オンラインで入手できます。 1週間も経たないうちに堅実な基盤を提供することができます。

また、Pythonにも慣れ親しむべきです。 少なくとも、Pythonで書かれたコードを読んで理解できるはずです。

## Environment Setup
* [Anaconda]()をPython 3.5以上でインストールしてください。  
* [CNTK]()をインストールするか[Tensorflow]()をインストールする  
* [h5py]()をインストールする  
* [Keras]()をインストールし、TensorFlow(デフォルト）またはCNTKで動作するように[Kerasバックエンド}()を設定します。  
* [AzCopy]()をインストールします。 AzCopy実行ファイルの場所をシステムパスに追加してください。  
* その他の依存関係をインストールします。   
anaconda環境から、rootまたは管理者として "InstallPackages.py"を実行します。    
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

## Simulator Package
* シミュレータパッケージ
このクックブックのチュートリアルのためのAirSimシミュレーション環境のスタンドアロンビルドを作成する。  
ここからビルドパッケージをダウンロードできます。　　
ファイルサイズが大きいため、AzCopyの使用を検討してください。 　　
パッケージをダウンロードした後、パッケージを解凍してPowerShellコマンドを実行します
```
.\AD_Cookbook_Start_AirSim.ps1 landscape
```
ランドスケープ環境でシミュレータを起動します。

## Hardware
* ハードウェア
このチュートリアルでは、コードを実行するためにGPUを使用することを強くお勧めします。  
単なるCPUを使用してモデルをトレーニングすることは可能ですが、トレーニングを完了するのには非常に時間がかかります。  
このチュートリアルは、Nvidia GTX970 GPUを使用して開発されました。  
その結果、トレーニング時間は約45分に短縮されました。

GPUを使用できない場合は、すべての依存関係とライブラリがインストールされている[AzureでDeep Learning VM](https://azuremarketplace.microsoft.com/en-us/marketplace/apps/microsoft-ads.dsvm-deep-learning)をスピンアップできます。
（このVMを使用している場合は、提供されているpy35環境を使用してください）。

## Dataset
* データセット
モデルのデータセットはかなり大きいです。  
ここからダウンロードできます。  
最初のノートブックでは、ダウンロードしたデータにアクセスする方法についてのガイダンスを提供します。  
最終的な圧縮されていないデータセットのサイズは約3.25GBです。  
（実際の自走車を訓練するのに必要なペタバイトのデータに比べて何もありませんが、このチュートリアルでは十分であるはずです）。  

## A note from the curators

