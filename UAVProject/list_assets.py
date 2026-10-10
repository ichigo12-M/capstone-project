import airsim


print("\n========================================")
print("AirSim Asset Inspector")
print("========================================\n")


client = airsim.MultirotorClient()

client.confirmConnection()


print("\nListing assets available in Blocks...")
print("----------------------------------------")


assets = client.simListAssets()


print(f"\nTotal assets found: {len(assets)}")


for i, asset in enumerate(assets):

    print(f"{i}: {asset}")


print("\n========================================")
print("Asset listing complete")
print("========================================")