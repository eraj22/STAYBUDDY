import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// Returns a validated capacity without changing the room when cancelled.
Future<int?> askRoomCapacity(BuildContext context, int current) async {
  final controller = TextEditingController(text: '$current');
  String? error;
  final result = await showDialog<int>(
    context: context,
    builder: (context) => StatefulBuilder(
      builder: (context, setDialogState) {
        void submit() {
          final capacity = int.tryParse(controller.text.trim());
          if (capacity == null || capacity < 1 || capacity > 1000) {
            setDialogState(
              () => error = 'Enter a whole number from 1 to 1000.',
            );
            return;
          }
          Navigator.pop(context, capacity);
        }

        return AlertDialog(
          title: const Text('Custom seater'),
          content: TextField(
            controller: controller,
            autofocus: true,
            keyboardType: TextInputType.number,
            inputFormatters: [
              FilteringTextInputFormatter.digitsOnly,
              LengthLimitingTextInputFormatter(4),
            ],
            decoration: InputDecoration(
              labelText: 'Number of beds',
              hintText: 'e.g. 8, 10, 12',
              errorText: error,
            ),
            onSubmitted: (_) => submit(),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context),
              child: const Text('Cancel'),
            ),
            TextButton(onPressed: submit, child: const Text('Apply')),
          ],
        );
      },
    ),
  );
  // The dialog may still animate out with its text field attached.
  await Future<void>.delayed(const Duration(milliseconds: 400));
  controller.dispose();
  return result;
}
